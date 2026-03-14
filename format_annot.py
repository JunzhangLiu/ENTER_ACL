import json
import random
import os
import pandas as pd
annots_original = pd.read_csv("Path to csv")
formatted_annots = []
unique_vid = set()
video_fn_to_path = {}
video_path = "Path to video"
for video_dir in os.listdir(video_path):
    for video_fn in os.listdir(f"{video_path}{video_dir}"):
        video_fn_to_path[".".join(video_fn.split(".")[:-1])] = f"{video_path}/{video_dir}/{video_fn}"
for idx,annot in annots_original.iterrows():
    question_id = annot['qid']
    question = annot['question']
    choices = [annot[f'a{i}'] for i in range(0,5)]
    answer = annot['answer']
    video_path = video_fn_to_path[str(annot['video'])]
    unique_vid.add(annot['video'])
    assert os.path.isfile(video_path)
    formatted_annot={"question_id":idx,"question":question,"choices":choices,"video_path":video_path,"answer":answer,"q_type":annot['type']}
    formatted_annots.append(formatted_annot)
json.dump(formatted_annots,open("data/nextqa_val.json",'w+'))