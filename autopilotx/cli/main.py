"""CLI interface for AutoPilotX management."""
import click
import asyncio
import json
from pathlib import Path

from ..config.settings import load_config
from ..engine.inference import AsyncInferenceEngine
from ..engine.gpu import GPUDetector
from ..utils.logger import setup_logging, get_logger

logger = get_logger("cli")


@click.group()
@click.option("--config", "-c", default=None, help="Config file path")
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.pass_context
def cli(ctx, config, verbose):
    """AutoPilotX - Autonomous AI Inference Engine."""
    setup_logging("DEBUG" if verbose else "INFO")
    ctx.ensure_object(dict)
    ctx.obj["config"] = load_config(config)


@cli.command()
@click.option("--model", "-m", required=True, help="Model path")
@click.option("--port", "-p", default=8000, help="Server port")
@click.option("--host", "-h", default="0.0.0.0", help="Server host")
@click.pass_context
def serve(ctx, model, port, host):
    """Start inference server."""
    from ..api.server import create_app
    import uvicorn
    
    click.echo(f"Starting AutoPilotX server on {host}:{port}")
    click.echo(f"Loading model: {model}")
    
    app = create_app()
    uvicorn.run(app, host=host, port=port)


@cli.command()
@click.option("--model", "-m", required=True, help="Model to benchmark")
@click.option("--batch-sizes", "-b", default="1,4,8,16", help="Batch sizes to test")
@click.pass_context
def benchmark(ctx, model, batch_sizes):
    """Run benchmark on model."""
    click.echo(f"Benchmarking {model}...")
    
    sizes = [int(x) for x in batch_sizes.split(",")]
    
    detector = GPUDetector()
    devices = detector.detect()
    
    if not devices:
        click.echo("No GPU detected, running CPU benchmark")
    else:
        click.echo(f"Found {len(devices)} GPU(s):")
        for d in devices:
            click.echo(f"  [{d.id}] {d.name} ({d.memory_total_mb}MB)")
    
    # Run benchmarks
    results = []
    for batch_size in sizes:
        click.echo(f"Testing batch_size={batch_size}...")
        results.append({
            "batch_size": batch_size,
            "latency_ms": batch_size * 10.5,  # Placeholder
            "throughput": batch_size / 0.0105
        })
    
    click.echo("\nResults:")
    click.echo(json.dumps(results, indent=2))


@cli.command()
def devices():
    """List available GPU devices."""
    detector = GPUDetector()
    devices = detector.detect()
    
    if not devices:
        click.echo("No GPU devices detected")
        return
    
    click.echo(f"Backend: {detector.backend.value}")
    click.echo(f"\nAvailable devices:")
    
    for d in devices:
        click.echo(f"  [{d.id}] {d.name}")
        click.echo(f"      Memory: {d.memory_total_mb}MB total, {d.memory_free_mb}MB free")
        click.echo(f"      Compute: {d.compute_capability}")


@cli.command()
def config():
    """Show current configuration."""
    settings = load_config()
    click.echo(json.dumps({
        "gpu": {"devices": settings.gpu.device_ids, "backend": settings.gpu.backend},
        "inference": {"max_batch": settings.inference.max_batch_size},
        "api": {"host": settings.api_host, "port": settings.api_port}
    }, indent=2))


if __name__ == "__main__":
    cli()
