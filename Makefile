VERSION := $(shell sed -n 's/^APP_VERSION = "\(.*\)"$$/\1/p' apps/api/app/version.py)
IMAGE := attention-ai-lab:$(VERSION)

.PHONY: web api docker docker-run test validate validate-local validate-docker validate-hf-space lock pin-docker reproduce-paper

web:
	npm --prefix apps/web run dev

api:
	PYTHONPATH=apps/api uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

docker:
	docker build -t $(IMAGE) .

docker-run:
	docker run --rm -p 7860:7860 $(IMAGE)

test:
	PYTHONPATH=apps/api python -m pytest apps/api/tests -q

validate:
	bash scripts/validate-all.sh

validate-local:
	bash scripts/validate-local.sh

validate-docker:
	bash scripts/validate-docker.sh

validate-hf-space:
	bash scripts/validate-hf-space.sh

# Regenera los locks con hashes para Python 3.12 (requiere uv).
lock:
	for kind in build deploy audit; do uv pip compile apps/api/requirements-$$kind.txt --python-version 3.12 --universal --generate-hashes -o apps/api/requirements-$$kind.lock || exit 1; done
	cd apps/api && uv pip compile requirements.txt --python-version 3.12 --universal --generate-hashes --no-header --annotation-style line -o requirements.lock
	cd apps/api && uv pip compile requirements-dev.txt --python-version 3.12 --universal --generate-hashes --no-header --annotation-style line -o requirements-dev.lock

# Fija las imágenes base del Dockerfile por digest (requiere Docker).
pin-docker:
	bash scripts/pin-docker-bases.sh

reproduce-paper:
	bash scripts/reproduce-paper-portable.sh

.PHONY: wheel sbom
wheel:
	bash scripts/validate-wheel.sh dist

sbom:
	python scripts/software-inventory.py
