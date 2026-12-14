"""Start the single-process local GPU API; no LAN binding, reload, or worker scaling."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True, help="Trusted stage1 package directory")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be in 1..65535")
    import uvicorn
    from src.local_api import create_app
    uvicorn.run(create_app(args.package), host="127.0.0.1", port=args.port,
                workers=1, reload=False, access_log=False, proxy_headers=False,
                loop="asyncio", http="h11", ws="none", limit_concurrency=8,
                backlog=16, timeout_keep_alive=5, timeout_graceful_shutdown=30)


if __name__ == "__main__":
    main()
