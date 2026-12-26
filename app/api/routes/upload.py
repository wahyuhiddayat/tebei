import os
from uuid import uuid4

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from app.core.config import IMAGE_EXTENSIONS
from app.core.rate_limit import limiter
from app.services.image_encoder import InvalidImageError, open_image

router = APIRouter()


@router.post("/image")
@limiter.limit("30/minute")
def upload_image(
    request: Request,
    image: UploadFile = File(...),
    caption: str = Form(...),
):
    """Upload a new image with a caption and insert it into the live index.

    The photo is searchable by its content immediately. The caption is shown with it.

    Raises:
        413: if the file exceeds ``MAX_UPLOAD_SIZE`` (default 5 MB).
        400: if the caption is blank, the file extension is not in
            ``IMAGE_EXTENSIONS``, or the file cannot be read as an image.
    """
    settings, pipeline = request.app.state.settings, request.app.state.pipeline
    caption = caption.strip()
    if not caption:
        raise HTTPException(status_code=400, detail="The caption must not be blank")

    image_bytes = image.file.read(settings.MAX_UPLOAD_SIZE + 1)
    if len(image_bytes) > settings.MAX_UPLOAD_SIZE:
        max_mb = settings.MAX_UPLOAD_SIZE / (1024 * 1024)
        raise HTTPException(
            status_code=413,
            detail=f"File size exceeds the limit of {max_mb:.0f} MB",
        )

    ext = os.path.splitext(image.filename or "")[1].lower()
    if ext not in IMAGE_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")

    # Encoding comes first so that a broken photo leaves nothing behind.
    try:
        embedding = pipeline.encoder.encode_images([open_image(image_bytes)])
    except InvalidImageError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    image_id = f"{uuid4().hex}{ext}"
    dest = os.path.join(settings.IMAGES_DIR, image_id)

    with open(dest, "wb") as f:
        f.write(image_bytes)

    try:
        pipeline.store.add(image_id, embedding, caption)
    except Exception:
        # A photo that no search can find would only take up space.
        os.remove(dest)
        raise

    return {
        "image_id": image_id,
        "image_url": f"/images/{image_id}",
        "caption": caption,
    }
