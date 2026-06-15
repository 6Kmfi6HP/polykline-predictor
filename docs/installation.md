# Installation

## Local Python

```bash
git clone https://github.com/asif0673ali/polykline-predictor.git
cd polykline-predictor
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
make smoke
```

## Docker Compose

```bash
cp .env.example .env
docker compose up --build
```

Open the dashboard at `http://localhost:8088/`.

## Notes

- Python 3.11+ is recommended.
- LightGBM may require native build tooling on some systems. The Dockerfile includes build essentials.
- The project can run offline smoke tests using synthetic data.
