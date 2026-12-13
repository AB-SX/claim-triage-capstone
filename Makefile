.PHONY: data corpus baseline train eval serve test
data:      ; cd scripts && python generate_dataset.py --out ../data
corpus:    ; PYTHONPATH=scripts python scripts/build_corpus.py
baseline:  ; python eval/run_eval.py --condition zero_shot && python eval/run_eval.py --condition few_shot && python eval/run_eval.py --condition base_rag
train:     ; for c in run1_r16 run2_r64 ablation_attn_only; do python scripts/train_qlora.py configs/$$c.yaml; done
eval:      ; python eval/run_eval.py --condition ft --backend hf --adapter $(ADAPTER) && python eval/run_eval.py --condition ft_rag --backend hf --adapter $(ADAPTER) && python eval/retrieval_recall.py --dense
quantize:  ; python scripts/merge_and_quantize.py $(ADAPTER)
serve:     ; docker compose up --build
test:      ; PYTHONPATH=src pytest -q
