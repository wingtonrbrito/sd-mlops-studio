"""Job queue management with Redis."""
import json
from datetime import datetime
from typing import Any
import redis.asyncio as redis

from app.models import JobStatus

# Global Redis connection
_redis: redis.Redis | None = None


async def init_redis(url: str = "redis://localhost:6379/0"):
    """Initialize Redis connection."""
    global _redis
    _redis = redis.from_url(url, decode_responses=True)


async def close_redis():
    """Close Redis connection."""
    global _redis
    if _redis:
        await _redis.close()
        _redis = None


def get_redis() -> redis.Redis:
    """Get Redis connection."""
    if _redis is None:
        raise RuntimeError("Redis not initialized. Call init_redis() first.")
    return _redis


async def enqueue_job(
    job_id: str,
    job_type: str,
    workflow: dict | None,
    params: dict,
) -> str:
    """
    Enqueue a job for processing.

    Args:
        job_id: Unique job identifier
        job_type: Type of job (generation, training)
        workflow: ComfyUI workflow (for generation jobs)
        params: Job parameters

    Returns:
        Job ID
    """
    r = get_redis()

    job_data = {
        "id": job_id,
        "type": job_type,
        "status": JobStatus.PENDING.value,
        "workflow": json.dumps(workflow) if workflow else None,
        "params": json.dumps(params),
        "created_at": datetime.utcnow().isoformat(),
        "updated_at": datetime.utcnow().isoformat(),
    }

    # Store job data
    await r.hset(f"job:{job_id}", mapping=job_data)

    # Add to queue
    queue_name = f"queue:{job_type}"
    await r.lpush(queue_name, job_id)

    return job_id


async def get_job_status(job_id: str) -> JobStatus | None:
    """Get the status of a job."""
    r = get_redis()
    status = await r.hget(f"job:{job_id}", "status")

    if status is None:
        return None

    return JobStatus(status)


async def update_job_status(job_id: str, status: JobStatus, **extra_data):
    """Update job status and optional extra data."""
    r = get_redis()

    update_data = {
        "status": status.value,
        "updated_at": datetime.utcnow().isoformat(),
    }

    for key, value in extra_data.items():
        if isinstance(value, (dict, list)):
            update_data[key] = json.dumps(value)
        else:
            update_data[key] = value

    await r.hset(f"job:{job_id}", mapping=update_data)


async def get_job_result(job_id: str) -> dict | None:
    """Get the result of a completed job."""
    r = get_redis()
    job_data = await r.hgetall(f"job:{job_id}")

    if not job_data:
        return None

    result = {}

    # Parse JSON fields
    for key, value in job_data.items():
        if key in ["params", "workflow", "result", "images"]:
            try:
                result[key] = json.loads(value) if value else None
            except json.JSONDecodeError:
                result[key] = value
        else:
            result[key] = value

    return result


async def get_queue_stats() -> dict:
    """Get queue statistics."""
    r = get_redis()

    try:
        # Check connection
        await r.ping()
        connected = True
    except Exception:
        return {"connected": False, "active": 0, "queued": 0}

    # Count jobs in different states
    generation_queued = await r.llen("queue:generation")
    training_queued = await r.llen("queue:training")

    # Count active jobs (this is simplified - in production, track in a set)
    active = 0  # Would track via worker heartbeats

    return {
        "connected": connected,
        "active": active,
        "queued": generation_queued + training_queued,
        "generation_queued": generation_queued,
        "training_queued": training_queued,
    }


async def dequeue_job(job_type: str, timeout: int = 0) -> str | None:
    """
    Dequeue a job for processing.

    Args:
        job_type: Type of job to dequeue
        timeout: Blocking timeout in seconds (0 for non-blocking)

    Returns:
        Job ID or None if queue is empty
    """
    r = get_redis()
    queue_name = f"queue:{job_type}"

    if timeout > 0:
        result = await r.brpop(queue_name, timeout=timeout)
        return result[1] if result else None
    else:
        return await r.rpop(queue_name)


async def get_job_data(job_id: str) -> dict | None:
    """Get full job data."""
    r = get_redis()
    data = await r.hgetall(f"job:{job_id}")

    if not data:
        return None

    # Parse JSON fields
    if data.get("workflow"):
        data["workflow"] = json.loads(data["workflow"])
    if data.get("params"):
        data["params"] = json.loads(data["params"])

    return data


async def store_job_result(job_id: str, result: dict):
    """Store job result."""
    r = get_redis()

    await r.hset(
        f"job:{job_id}",
        mapping={
            "result": json.dumps(result),
            "status": JobStatus.COMPLETED.value,
            "completed_at": datetime.utcnow().isoformat(),
            "updated_at": datetime.utcnow().isoformat(),
        },
    )


async def store_job_error(job_id: str, error: str):
    """Store job error."""
    r = get_redis()

    await r.hset(
        f"job:{job_id}",
        mapping={
            "error": error,
            "status": JobStatus.FAILED.value,
            "updated_at": datetime.utcnow().isoformat(),
        },
    )
