# Maintainer Checklist

Before making the repository public:

- [ ] Replace `asif0673ali` badge and clone URLs in `README.md` and docs.
- [ ] Confirm the default branch name is `main` or update CI branches.
- [ ] Ensure `.env`, databases, logs, virtual environments, and model binaries are not committed.
- [ ] Run `make clean`, `make compile`, `make test`, and `make smoke`.
- [ ] Review `DISCLAIMER.md` for wording appropriate to your jurisdiction.
- [ ] Decide whether to publish trained model artifacts separately from the source repository.
- [ ] Add repository topics: `polymarket`, `crypto`, `lightgbm`, `forecasting`, `fastapi`, `market-microstructure`.
- [ ] Enable branch protection and required CI checks.
