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
    "question_id": ...,
    "question": ..., // The question
    "choices": ..., // All the choices, leave blank if it's a short answer question
    "video_path": ..., // Path to the video file
    "answer": ..., // The correct answer of the question
    "q_type": ... // Type of question, Temporal, causal .etc
}
```

Then, run:
```bash
python do_pipeline.py --annot-path $path_to_annot --gemini-key $geminiKey --openai-key $openai_key --save-file $where_to_save_file
```

