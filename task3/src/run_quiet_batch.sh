#!/bin/bash
# T3-2 pruning + T3-3 n-gram re-test on the 21 detail cases, same session, sequential.
PY=.venv/Scripts/python.exe
C="--cases task3/artifacts/chatbot/cases_detail21.jsonl --stream"
SA="--cache-ram 0 --ctx-checkpoints 8"
run(){ tag=$1; shift; echo "=== $tag $(date)"; $PY task3/src/4_cpu_chatbot.py $C --tag $tag "$@" > task3/artifacts/chatbot/run_$tag.log 2>&1; echo "exit $?"; }
run q_base --server-args="$SA"
run q_prune8 --prune-top 8 --server-args="$SA"
run q_prune12 --prune-top 12 --server-args="$SA"
run q_ng48 --server-args="$SA --spec-type ngram-simple --spec-ngram-simple-size-n 4 --spec-ngram-simple-size-m 8"
run q_ng36 --server-args="$SA --spec-type ngram-simple --spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 6"
run q_base2 --server-args="$SA"
echo "=== ALL DONE $(date)"
