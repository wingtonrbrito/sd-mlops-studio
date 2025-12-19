"""Workflow management endpoints."""
import json
import uuid
from datetime import datetime
from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File

from app.config import Settings, get_settings
from app.models import WorkflowInfo, WorkflowCreate

router = APIRouter()

# In-memory workflow storage (replace with database in production)
WORKFLOWS: dict[str, dict] = {}


@router.get("/workflows", response_model=list[WorkflowInfo])
async def list_workflows(
    category: str | None = None,
    settings: Settings = Depends(get_settings),
):
    """List all available ComfyUI workflows."""
    workflows = []

    # Load built-in workflows
    builtin_path = Path(__file__).parent.parent.parent.parent / "comfyui" / "workflows"
    if builtin_path.exists():
        for wf_file in builtin_path.glob("*.json"):
            with open(wf_file) as f:
                wf_data = json.load(f)
                wf_info = WorkflowInfo(
                    id=wf_file.stem,
                    name=wf_data.get("_meta", {}).get("name", wf_file.stem),
                    description=wf_data.get("_meta", {}).get("description", ""),
                    category=wf_data.get("_meta", {}).get("category", "custom"),
                    required_inputs=wf_data.get("_meta", {}).get("required_inputs", []),
                    optional_inputs=wf_data.get("_meta", {}).get("optional_inputs", []),
                    created_at=datetime.fromtimestamp(wf_file.stat().st_ctime),
                    updated_at=datetime.fromtimestamp(wf_file.stat().st_mtime),
                )
                workflows.append(wf_info)

    # Add custom workflows
    for wf_id, wf_data in WORKFLOWS.items():
        workflows.append(WorkflowInfo(**wf_data))

    # Filter by category if specified
    if category:
        workflows = [w for w in workflows if w.category == category]

    return workflows


@router.get("/workflows/{workflow_id}")
async def get_workflow(workflow_id: str, settings: Settings = Depends(get_settings)):
    """Get a specific workflow by ID."""
    # Check built-in workflows
    builtin_path = Path(__file__).parent.parent.parent.parent / "comfyui" / "workflows"
    wf_file = builtin_path / f"{workflow_id}.json"

    if wf_file.exists():
        with open(wf_file) as f:
            return json.load(f)

    # Check custom workflows
    if workflow_id in WORKFLOWS:
        return WORKFLOWS[workflow_id]

    raise HTTPException(status_code=404, detail="Workflow not found")


@router.post("/workflows", response_model=WorkflowInfo)
async def create_workflow(workflow: WorkflowCreate):
    """Upload a new custom workflow."""
    workflow_id = str(uuid.uuid4())[:8]

    wf_data = {
        "id": workflow_id,
        "name": workflow.name,
        "description": workflow.description,
        "category": workflow.category,
        "required_inputs": extract_required_inputs(workflow.workflow_json),
        "optional_inputs": extract_optional_inputs(workflow.workflow_json),
        "created_at": datetime.utcnow(),
        "updated_at": datetime.utcnow(),
        "workflow_json": workflow.workflow_json,
    }

    WORKFLOWS[workflow_id] = wf_data

    return WorkflowInfo(**{k: v for k, v in wf_data.items() if k != "workflow_json"})


@router.post("/workflows/upload")
async def upload_workflow(
    file: UploadFile = File(...),
    name: str | None = None,
    description: str = "",
    category: str = "custom",
):
    """Upload a workflow JSON file."""
    if not file.filename.endswith(".json"):
        raise HTTPException(status_code=400, detail="File must be JSON")

    content = await file.read()

    try:
        workflow_json = json.loads(content)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid JSON")

    workflow_id = str(uuid.uuid4())[:8]
    wf_name = name or file.filename.replace(".json", "")

    wf_data = {
        "id": workflow_id,
        "name": wf_name,
        "description": description,
        "category": category,
        "required_inputs": extract_required_inputs(workflow_json),
        "optional_inputs": extract_optional_inputs(workflow_json),
        "created_at": datetime.utcnow(),
        "updated_at": datetime.utcnow(),
        "workflow_json": workflow_json,
    }

    WORKFLOWS[workflow_id] = wf_data

    return WorkflowInfo(**{k: v for k, v in wf_data.items() if k != "workflow_json"})


@router.delete("/workflows/{workflow_id}")
async def delete_workflow(workflow_id: str):
    """Delete a custom workflow."""
    if workflow_id not in WORKFLOWS:
        raise HTTPException(status_code=404, detail="Workflow not found or is built-in")

    del WORKFLOWS[workflow_id]
    return {"message": "Workflow deleted", "id": workflow_id}


def extract_required_inputs(workflow_json: dict) -> list[str]:
    """Extract required input fields from workflow."""
    required = []

    for node_id, node in workflow_json.items():
        if node_id.startswith("_"):
            continue

        class_type = node.get("class_type", "")

        # Common input nodes
        if class_type in ["CLIPTextEncode", "CLIPTextEncodeSDXL"]:
            required.append("prompt")
        elif class_type == "LoadImage":
            required.append("image")
        elif class_type == "KSampler":
            if "seed" not in required:
                required.append("seed")

    return list(set(required))


def extract_optional_inputs(workflow_json: dict) -> list[str]:
    """Extract optional input fields from workflow."""
    optional = []

    for node_id, node in workflow_json.items():
        if node_id.startswith("_"):
            continue

        class_type = node.get("class_type", "")

        if "LoRA" in class_type:
            optional.append("lora")
        elif "ControlNet" in class_type:
            optional.append("controlnet")
        elif "IPAdapter" in class_type:
            optional.append("ipadapter")

    return list(set(optional))
