"""ComfyUI client for workflow execution."""
import asyncio
import json
import uuid
from typing import Any
import aiohttp
import websockets


class ComfyUIClient:
    """Client for interacting with ComfyUI server."""

    def __init__(self, base_url: str = "http://localhost:8188"):
        self.base_url = base_url.rstrip("/")
        self.ws_url = base_url.replace("http", "ws") + "/ws"
        self.client_id = str(uuid.uuid4())

    async def check_connection(self) -> bool:
        """Check if ComfyUI server is reachable."""
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    f"{self.base_url}/system_stats", timeout=aiohttp.ClientTimeout(total=5)
                ) as response:
                    return response.status == 200
        except Exception:
            return False

    async def get_gpu_info(self) -> dict | None:
        """Get GPU information from ComfyUI."""
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(f"{self.base_url}/system_stats") as response:
                    if response.status == 200:
                        data = await response.json()
                        devices = data.get("devices", [])
                        if devices:
                            gpu = devices[0]
                            return {
                                "available": True,
                                "name": gpu.get("name", "Unknown"),
                                "memory_total": gpu.get("vram_total", 0) / (1024**3),
                                "memory_free": gpu.get("vram_free", 0) / (1024**3),
                            }
                        return {"available": False}
        except Exception:
            return None

    async def queue_prompt(self, workflow: dict) -> str:
        """Queue a workflow for execution and return the prompt ID."""
        payload = {"prompt": workflow, "client_id": self.client_id}

        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.base_url}/prompt",
                json=payload,
            ) as response:
                if response.status != 200:
                    error = await response.text()
                    raise Exception(f"Failed to queue prompt: {error}")

                data = await response.json()
                return data["prompt_id"]

    async def get_history(self, prompt_id: str) -> dict | None:
        """Get execution history for a prompt."""
        async with aiohttp.ClientSession() as session:
            async with session.get(f"{self.base_url}/history/{prompt_id}") as response:
                if response.status == 200:
                    data = await response.json()
                    return data.get(prompt_id)
                return None

    async def get_image(self, filename: str, subfolder: str = "", type: str = "output") -> bytes:
        """Get generated image from ComfyUI."""
        params = {"filename": filename, "subfolder": subfolder, "type": type}

        async with aiohttp.ClientSession() as session:
            async with session.get(f"{self.base_url}/view", params=params) as response:
                if response.status == 200:
                    return await response.read()
                raise Exception(f"Failed to get image: {response.status}")

    async def execute_workflow(
        self,
        workflow: dict,
        timeout: int = 300,
        progress_callback: callable | None = None,
    ) -> dict:
        """
        Execute a workflow and wait for results.

        Args:
            workflow: ComfyUI workflow JSON
            timeout: Maximum wait time in seconds
            progress_callback: Optional callback for progress updates

        Returns:
            Dict with execution results including output images
        """
        prompt_id = await self.queue_prompt(workflow)

        # Connect to WebSocket for progress updates
        async with websockets.connect(f"{self.ws_url}?clientId={self.client_id}") as ws:
            start_time = asyncio.get_event_loop().time()

            while True:
                if asyncio.get_event_loop().time() - start_time > timeout:
                    raise TimeoutError("Workflow execution timed out")

                try:
                    message = await asyncio.wait_for(ws.recv(), timeout=1.0)
                    data = json.loads(message)

                    msg_type = data.get("type")

                    if msg_type == "progress":
                        if progress_callback:
                            progress_callback(
                                data["data"]["value"],
                                data["data"]["max"],
                            )

                    elif msg_type == "executing":
                        node = data["data"].get("node")
                        if node is None:
                            # Execution complete
                            break

                    elif msg_type == "execution_error":
                        raise Exception(f"Execution error: {data['data']}")

                except asyncio.TimeoutError:
                    continue

        # Get results from history
        history = await self.get_history(prompt_id)

        if not history:
            raise Exception("No execution history found")

        # Extract output images
        outputs = history.get("outputs", {})
        images = []

        for node_id, node_output in outputs.items():
            if "images" in node_output:
                for img in node_output["images"]:
                    image_data = await self.get_image(
                        img["filename"],
                        img.get("subfolder", ""),
                        img.get("type", "output"),
                    )
                    images.append(
                        {
                            "filename": img["filename"],
                            "data": image_data,
                            "type": img.get("type", "output"),
                        }
                    )

        return {
            "prompt_id": prompt_id,
            "images": images,
            "execution_time": asyncio.get_event_loop().time() - start_time,
        }

    async def get_queue_status(self) -> dict:
        """Get current queue status."""
        async with aiohttp.ClientSession() as session:
            async with session.get(f"{self.base_url}/queue") as response:
                if response.status == 200:
                    return await response.json()
                return {"queue_running": [], "queue_pending": []}

    async def cancel_queue(self, prompt_id: str | None = None):
        """Cancel queued prompts."""
        payload = {"clear": True} if prompt_id is None else {"delete": [prompt_id]}

        async with aiohttp.ClientSession() as session:
            async with session.post(f"{self.base_url}/queue", json=payload) as response:
                return response.status == 200

    async def get_object_info(self) -> dict:
        """Get information about available ComfyUI nodes."""
        async with aiohttp.ClientSession() as session:
            async with session.get(f"{self.base_url}/object_info") as response:
                if response.status == 200:
                    return await response.json()
                return {}

    async def upload_image(self, image_data: bytes, filename: str) -> dict:
        """Upload an image to ComfyUI."""
        data = aiohttp.FormData()
        data.add_field("image", image_data, filename=filename, content_type="image/png")

        async with aiohttp.ClientSession() as session:
            async with session.post(f"{self.base_url}/upload/image", data=data) as response:
                if response.status == 200:
                    return await response.json()
                raise Exception(f"Failed to upload image: {response.status}")
