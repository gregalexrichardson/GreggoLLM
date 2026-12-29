mod gemm;
use clap::{Parser, ValueEnum};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use std::{process::Command, time::Instant};

#[derive(Clone, Copy, ValueEnum, PartialEq)]
enum Mode {
    Single,
    Separate,
    Parallel,
}

#[derive(Parser)]
struct Args {
    #[arg(value_parser=["1K","1M","10M","100M","1B"])]
    phase: String,
    #[arg(long)]
    max_steps: u64,
    #[arg(long, default_value_t = 10)]
    batch_size: u32,
    #[arg(long, default_value_t = 512)]
    context_length: u32,
    #[arg(long, default_value_t = 768)]
    d_model: u32,
    #[arg(long, default_value_t = 12)]
    n_layers: u32,
    #[arg(long, default_value_t = 12)]
    n_heads: u32,
    #[arg(long, default_value_t = 0.0003)]
    learning_rate: f64,
    #[arg(long, default_value_t = 100)]
    eval_interval: u64,
    #[arg(long, default_value_t = 10)]
    eval_batches: u32,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long)]
    checkpoint: Option<String>,
    #[arg(long)]
    resume: bool,
    /// Separate runs two independent jobs. Parallel splits one global batch.
    #[arg(long, value_enum, default_value = "single")]
    mode: Mode,
    #[arg(long, default_value_t = 0)]
    gpu: u32,
    /// Time training only. Never write a checkpoint.
    #[arg(long)]
    benchmark: bool,
    /// Use PyTorch linear layers with FP32 accumulation instead of native HGEMM.
    #[arg(long)]
    fp32_accumulation: bool,
    #[arg(long, default_value_t = 3)]
    warmup: u64,
    #[arg(long, hide = true)]
    worker: Option<u32>,
}

extern "C" {
    fn norm_cuda(a: usize, b: usize, n: i32, partials: usize, stream: usize) -> i32;
    fn adam_cuda(
        a: usize,
        b: usize,
        n: i32,
        w: usize,
        m: usize,
        v: usize,
        model: usize,
        factor: f32,
        lr: f32,
        c1: f32,
        c2: f32,
        stream: usize,
    ) -> i32;
}

fn check(code: i32) -> PyResult<()> {
    if code != 0 {
        return Err(PyValueError::new_err(format!("CUDA error {code}")));
    }
    Ok(())
}

fn ptr(t: Bound<PyAny>) -> PyResult<usize> {
    t.call_method0("data_ptr")?.extract()
}

fn train(py: Python, args: Args) -> PyResult<()> {
    let devices = if args.mode == Mode::Parallel {
        vec![0, 1]
    } else {
        vec![args.gpu]
    };
    let kwargs = PyDict::new(py);
    macro_rules! pass { ($($field:ident),*)=>{$(kwargs.set_item(stringify!($field),&args.$field)?;)*} }
    pass!(
        phase,
        batch_size,
        context_length,
        d_model,
        n_heads,
        n_layers,
        learning_rate,
        seed,
        eval_batches,
        checkpoint,
        resume,
        benchmark,
        fp32_accumulation
    );
    let config = py
        .import("types")?
        .getattr("SimpleNamespace")?
        .call((), Some(&kwargs))?;
    py.import("backend")?
        .setattr("hgemm", wrap_pyfunction!(gemm::hgemm, py)?)?;
    let backend = py
        .import("backend")?
        .getattr("Backend")?
        .call1((config, &devices))?;
    let start = backend.getattr("step")?.extract::<u64>()?;
    if args.max_steps <= start || (args.benchmark && args.max_steps - start <= args.warmup) {
        return Err(PyValueError::new_err(
            "max-steps must exceed resumed step plus benchmark warmup",
        ));
    }
    let replicas = backend.getattr("replicas")?;
    let primary = replicas.get_item(0)?;
    let n = backend
        .getattr("w")?
        .call_method0("numel")?
        .extract::<i32>()?;
    if n > i32::MAX - 1024 * 256 {
        return Err(PyValueError::new_err("too many parameters"));
    }
    let a = ptr(primary.getattr("grads")?)?;
    let b = if devices.len() == 2 {
        ptr(backend.getattr("peer")?)?
    } else {
        0
    };
    let model = ptr(primary.getattr("weights")?)?;
    let w = ptr(backend.getattr("w")?)?;
    let m = ptr(backend.getattr("m")?)?;
    let v = ptr(backend.getattr("v")?)?;
    let partials = backend.getattr("partials")?;
    let sums = ptr(partials.clone())?;
    let stream = backend.getattr("stream")?.extract::<usize>()?;
    let mut scale = backend.getattr("scale")?.extract::<f64>()?;
    let cuda = py.import("torch")?.getattr("cuda")?;
    let sync = || -> PyResult<()> {
        for d in &devices {
            cuda.call_method1("synchronize", (*d,))?;
        }
        Ok(())
    };
    println!(
        "GPU {devices:?}  {n} parameters  global batch {}",
        args.batch_size
    );
    backend.call_method0("prepare")?;
    let mut timer = Instant::now();
    for step in start + 1..=args.max_steps {
        if args.benchmark && step - start - 1 == args.warmup {
            sync()?;
            timer = Instant::now();
        }
        backend.call_method0("sample")?;
        loop {
            for i in 0..devices.len() {
                let batch = backend.getattr("batch")?.get_item(i)?;
                replicas
                    .get_item(i)?
                    .call_method1("launch", (batch.get_item(0)?, batch.get_item(1)?, scale))?;
            }
            backend.call_method0("gather")?;
            // Backend owns all contiguous buffers for the entire loop. PyTorch peer
            // copies order both devices' current streams before the reduction.
            unsafe {
                check(norm_cuda(a, b, n, sums, stream))?;
            }
            let norm = partials
                .call_method0("sum")?
                .call_method0("item")?
                .extract::<f64>()?
                .sqrt()
                / scale;
            if !norm.is_finite() {
                scale *= 0.5;
                if scale < 1. {
                    return Err(PyValueError::new_err("nonfinite gradient at scale 1"));
                }
                eprintln!("GPU {devices:?} retrying step {step} with loss scale {scale}");
                continue;
            }
            let factor = (1. / (scale * (norm + 1e-6).max(1.))) as f32;
            let correction = |beta: f64| (1. / (1. - beta.powf(step as f64))) as f32;
            unsafe {
                check(adam_cuda(
                    a,
                    b,
                    n,
                    w,
                    m,
                    v,
                    model,
                    factor,
                    args.learning_rate as f32,
                    correction(0.9),
                    correction(0.999),
                    stream,
                ))?;
            }
            backend.call_method0("broadcast")?;
            break;
        }
        if !args.benchmark
            && (step == 1 || step % args.eval_interval == 0 || step == args.max_steps)
        {
            let loss = backend.call_method0("loss")?.extract::<f64>()?;
            let val = backend.call_method0("evaluate")?.extract::<f64>()?;
            println!(
                "GPU {devices:?} step {step}/{} train {loss:.4} validation {val:.4}",
                args.max_steps
            );
            backend.call_method1("save", (step, scale))?;
            println!("Saved {}", backend.getattr("path")?);
        }
    }
    sync()?;
    if args.benchmark {
        let secs = timer.elapsed().as_secs_f64();
        let count = args.max_steps - start - args.warmup;
        let throughput = count as f64 * args.batch_size as f64 * args.context_length as f64 / secs;
        let loss = backend.call_method0("loss")?.extract::<f64>()?;
        println!(
            "GPU {devices:?} {count} steps in {secs:.3}s  {throughput:.0} tokens/s  loss {loss:.4}"
        );
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = Args::parse();
    if args.batch_size == 0
        || args.eval_batches == 0
        || args.eval_interval == 0
        || !(args.learning_rate > 0. && args.learning_rate.is_finite())
        || (args.mode == Mode::Parallel && args.batch_size < 2)
    {
        return Err("invalid batch, evaluation interval/count or learning rate".into());
    }
    if args.mode == Mode::Separate {
        if let Some(gpu) = args.worker {
            args.gpu = gpu;
            args.seed = args.seed.checked_add(gpu as u64).ok_or("seed overflow")?;
            let base = args.checkpoint.unwrap_or_else(|| {
                format!(
                    "{}/../../checkpoints/{}/latest.pt",
                    env!("CARGO_MANIFEST_DIR"),
                    args.phase
                )
            });
            args.checkpoint = Some(format!("{base}.gpu{gpu}.pt"));
        } else {
            let spawn = |gpu: &str| {
                Command::new(std::env::current_exe()?)
                    .args(std::env::args_os().skip(1))
                    .args(["--worker", gpu])
                    .spawn()
            };
            let mut first = spawn("0")?;
            let mut second = spawn("1")?;
            let ok = first.wait()?.success() & second.wait()?.success();
            if !ok {
                return Err("independent training failed".into());
            }
            return Ok(());
        }
    }
    Python::attach(|py| train(py, args).map_err(|e| e.print(py)))
        .map_err(|_| "training failed".into())
}
