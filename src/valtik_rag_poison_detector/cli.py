"""Click-based CLI entry point."""

from __future__ import annotations

import sys
from pathlib import Path

import click

from . import __user_agent__, __version__
from .backends import get_backend, supported_backends
from .checks import CHECK_DESCRIPTIONS, run_checks
from .report import CollectionStats, Report, Severity


def _list_checks_callback(ctx: click.Context, _param: click.Parameter, value: bool) -> None:
    if not value or ctx.resilient_parsing:
        return
    for cid, desc in CHECK_DESCRIPTIONS.items():
        click.echo(f"  {cid}  {desc}")
    ctx.exit(0)


@click.command(
    context_settings={"help_option_names": ["-h", "--help"]},
    epilog=(
        "BACKEND is one of: pinecone, weaviate, chroma, qdrant, pgvector.\n\n"
        "Examples:\n"
        "  rag-poison-detector pinecone https://index-abc.svc.aped-4627-b74a.pinecone.io --api-key pcsk_...\n"
        "  rag-poison-detector chroma http://localhost:8000\n"
        "  rag-poison-detector pgvector \"postgresql://user:pass@host/db?sslmode=require\""
    ),
)
@click.version_option(version=__version__, prog_name="rag-poison-detector")
@click.option(
    "--list-checks",
    is_flag=True,
    is_eager=True,
    expose_value=False,
    callback=_list_checks_callback,
    help="Print check ID reference and exit.",
)
@click.argument("backend", type=click.Choice(supported_backends(), case_sensitive=False), metavar="BACKEND")
@click.argument("url", metavar="URL")
@click.option("--api-key", default=None, help="API key for authenticated backends (Pinecone, Weaviate, Qdrant).")
@click.option("--collection", "collections", multiple=True, help="Limit to a specific collection (repeatable).")
@click.option("--sample-size", type=int, default=10_000, show_default=True, help="Max vectors to fetch per collection.")
@click.option("--checks", "checks_opt", default=None, help="Comma-separated subset of RP1-RP6. Default: all.")
@click.option("--json", "as_json", is_flag=True, default=False, help="Machine-readable JSON output to stdout.")
@click.option("--output", type=click.Path(dir_okay=False, path_type=Path), default=None, help="Write full JSON report to file.")
@click.option(
    "--fail-on",
    type=click.Choice(["info", "low", "medium", "high", "critical"], case_sensitive=False),
    default=None,
    help="Exit 1 if any finding at or above this severity is present.",
)
def main(
    backend: str,
    url: str,
    api_key: str | None,
    collections: tuple[str, ...],
    sample_size: int,
    checks_opt: str | None,
    as_json: bool,
    output: Path | None,
    fail_on: str | None,
) -> None:
    """Connect to a vector database and scan for poisoned documents,
    prompt injection, invisible Unicode, and AgentPoison-style backdoor
    triggers. Read-only.

    BACKEND one of: pinecone, weaviate, chroma, qdrant, pgvector.
    URL     is the backend endpoint URL or connection string.
    """
    selected = None
    if checks_opt:
        selected = [c.strip().upper() for c in checks_opt.split(",") if c.strip()]

    try:
        be = get_backend(backend, url=url, api_key=api_key)
    except ImportError as e:
        click.echo(f"error: {e}", err=True)
        sys.exit(2)
    except Exception as e:
        click.echo(f"error: failed to connect to backend: {e}", err=True)
        sys.exit(2)

    target = _short_target(url)
    report = Report(backend=backend, target=target)

    try:
        available = be.list_collections()
    except Exception as e:
        click.echo(f"error: list_collections failed: {e}", err=True)
        sys.exit(2)

    to_scan = list(collections) if collections else available
    if not to_scan:
        # Pinecone's list_indexes may return nothing if only one index is
        # addressable via the provided URL — try the provided URL as the
        # lone collection when the user explicitly gave one.
        if backend == "pinecone" and url:
            to_scan = [url.split("//", 1)[-1].split(".")[0]]
        else:
            click.echo("warning: backend reports no collections", err=True)

    for col in to_scan:
        try:
            docs = list(be.fetch_vectors(col, limit=sample_size))
        except Exception as e:
            click.echo(f"error: fetch_vectors({col}) failed: {e}", err=True)
            continue
        stats = CollectionStats(name=col, sampled=len(docs))
        report.collections.append(stats)
        run_checks(selected, docs, col, report)

    # Emit
    if as_json:
        click.echo(report.to_json())
    else:
        click.echo(_banner())
        click.echo(report.render_text())

    if output:
        output.write_text(report.to_json())
        if not as_json:
            click.echo(f"\n    Full JSON report: {output}")

    # Exit code
    exit_code = 0
    if fail_on:
        threshold = Severity(fail_on.lower())
        max_sev = report.max_severity()
        if max_sev and max_sev.rank >= threshold.rank:
            exit_code = 1
    if not as_json:
        click.echo(f"    Exit: {exit_code}")
    sys.exit(exit_code)


def _banner() -> str:
    return f"[valtik-rag-poison-detector {__version__}]  User-Agent: {__user_agent__}"


def _short_target(url: str) -> str:
    # Trim creds from DB URIs and long hosts for display
    if "@" in url and "://" in url:
        scheme, rest = url.split("://", 1)
        _creds, host = rest.split("@", 1)
        return f"{scheme}://{host.split('?')[0]}"
    return url[:80]


if __name__ == "__main__":  # pragma: no cover
    main()
