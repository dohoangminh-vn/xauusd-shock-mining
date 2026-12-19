# Lối tắt cho macOS/Linux. Trên Windows dùng trực tiếp các lệnh python tương ứng (README §6).
PY ?= python

.PHONY: setup test test-infra test-tv1 test-tv2 test-tv3 test-tv4 strict todo data label features unsupervised models audit final-test all

setup:            ; $(PY) -m pip install -r requirements.txt
test:             ; $(PY) -m pytest
test-infra:       ; $(PY) -m pytest -m infra
test-tv1:         ; $(PY) -m pytest -m tv1
test-tv2:         ; $(PY) -m pytest -m tv2
test-tv3:         ; $(PY) -m pytest -m tv3
test-tv4:         ; $(PY) -m pytest -m tv4
strict:           ; STRICT_TODO=1 $(PY) -m pytest
todo:             ; $(PY) scripts/todo_report.py
data:             ; $(PY) -m src.pipeline data
label:            ; $(PY) -m src.pipeline label
features:         ; $(PY) -m src.pipeline features
unsupervised:     ; $(PY) -m src.pipeline unsupervised
models:           ; $(PY) -m src.pipeline models
audit:            ; $(PY) -m src.pipeline audit
final-test:       ; $(PY) -m src.pipeline final-test
all:              ; $(PY) -m src.pipeline all
