# tests/conformance

Cross-backend behavior that must agree through the shared
`unigym.backend_contract.Backend` contract. The suite uses the deterministic
pure-numpy fake in `tests/_support/fakes/backend_contract.py`; conformance
tests import it only from `tests._support.fakes.backend_contract`.

Real backends are selected by CI lanes. No real simulator, GPU or external
asset belongs in this directory.
