# ENTER

### Installing Environment:

```bash
conda create --name ENTER python=3.9
conda activate ENTER
pip install -r requirements.txt
```

### Running:

First, format the annotations in the form of 
```json
{
    "question_id": "0",
    "question": "What did the person do before ...",
    "choices": "A. He was playing video games\n B. He was eating food ...", 
    "video_path": "/path/to/video/file.mp4", 
    "answer": "A", 
    "q_type": "temporal"
}
```

Then, run:
```bash
python do_pipeline.py --annot-path $path_to_annot --gemini-key $geminiKey --openai-key $openai_key --save-file $where_to_save_file
```

