CUDA_VISIBLE_DEVICES=0 python do_pipeline.py --annot-path data/nextqa_val.json --gemini-key $0 --openai-key $1 --save-file answer_cache/nextqa_remove_caption_test1.json
