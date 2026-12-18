"""RQ worker entry point: python -m app.worker"""
from rq import Worker

from app.core.queue import queue, redis_conn

if __name__ == "__main__":
    # "collection" (periodic competitor sampling, p7_references.scheduler) is served first; jobs are short.
    Worker([queue("collection"), queue("default")], connection=redis_conn()).work(with_scheduler=True)
