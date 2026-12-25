#!/usr/bin/env bash
# Prepares a rented Linux GPU machine and runs the search experiment.
# Run it from the repository root, first with 'rehearse' and then with 'compare'.
# It needs data/raw/captions.txt and data/raw/photo-checksums.txt. Finished steps
# are skipped, so the same command continues after a stop.
set -euo pipefail

PHOTOS_URL=${PHOTOS_URL:-https://huggingface.co/datasets/nlphuji/flickr30k/resolve/2b239befc81b6e3f035ce6bd52f5f4d60f5625f7/flickr30k-images.zip}

log() { echo "$(date '+%F %T') SETUP $*"; }
trap 'log "FAILED in line $LINENO"' ERR

if [ ! -f env/installed ]; then
  log "installing Python packages"
  command -v uv > /dev/null || python3 -m pip install -q uv
  uv venv -q --clear --python 3.11 env
  uv pip install -q --python env/bin/python -r requirements.txt -c constraints.txt
  touch env/installed
fi
source env/bin/activate
python -c "import torch; assert torch.cuda.is_available(), 'No GPU found'"

if [ ! -f data/photos-verified ]; then
  log "downloading photos"
  curl -fsSL --retry 5 -C - -o data/photos.zip "$PHOTOS_URL"
  log "unpacking and verifying photos"
  rm -rf data/unzipped data/raw/Images
  python -m zipfile -e data/photos.zip data/unzipped
  mkdir -p data/raw/Images
  find data/unzipped -name '*.jpg' -not -path '*__MACOSX*' -print0 |
    xargs -0 -n 500 sh -c 'mv "$@" data/raw/Images/' _
  python -m evaluation.check_photos verify data/raw/Images data/raw/photo-checksums.txt
  rm -rf data/photos.zip data/unzipped
  touch data/photos-verified
fi

if [ ! -f data/models-downloaded ]; then
  log "downloading models"
  python -m evaluation.download_models
  touch data/models-downloaded
fi
# A slow connection must not fail or delay a run.
export HF_HUB_OFFLINE=1

log "machine ready"
exec python -m evaluation.experiment "$@" --workers 8
