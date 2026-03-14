import json
from collections import defaultdict
import os
import contextlib
import io
from transformers import AutoTokenizer, AutoModelForCausalLM
import os
import sys
import torch
import pandas as pd
import re
import random
import time
import transformers
import google.generativeai as genai
import google.generativeai.generative_models as genmodel
import os
import time
import pandas as pd
import json
from tqdm import tqdm
from pyvis.network import Network
import math
from google.generativeai.types import HarmCategory, HarmBlockThreshold
import cv2 
import numpy as np
from utils import *
from run_test_code import *
from word2number import w2n
from transformers import AutoProcessor
from utils import *
from ground_clip import *
from generate_caption_graph_code import *
import argparse
from graph_api import *
import traceback
random.seed(10)
torch.manual_seed(10)
np.random.seed(10)
DEPTH = 3
ANSWER_RETRY = 3
print(DEPTH,ANSWER_RETRY)

def extract_answer(question,choices,answer,tokenizer,answerer):
    choices_str = '\n'.join([f'{idx}. {c}' for (idx,c) in zip('ABCDE',choices)])
    all_indices = ', '.join('ABCDE'[:len(choices)-1])+ f", or {'ABCDE'[len(choices)-1]}"
    letter_range = f"A-{'ABCDE'[len(choices)-1]}"
    num_choices =len(choices)
    messages = [
        {"role": "system", "content": f"You will be given a text reasoning for a multiple choice question with {num_choices} possible choices from A to {'ABCDE'[len(choices)-1]}. You need to extract the chosen answer expressed in one single letter. Your output must contain one and only one letter from {letter_range} and nothing else."},
        {"role": "user", "content": f"Text reasoning: {answer}\n All possible choices: {choices_str}\n Which choice, {all_indices}, is chosen? "}
    ]
    with torch.no_grad():
        answer = generate_language(tokenizer,answerer, messages)
    # choice_idx = tokenizer.decode(response, skip_special_tokens=True).strip()
    match = re.search(r'[A-E]', answer)
    return match.group(0) if match else random.choice('ABCDE')

def main(annots,gemini_key,openai_key,save_file):
    save_results = json.load(open(save_file,'r')) if os.path.isfile(save_file) else dict()

    model_name = "meta-llama/Meta-Llama-3.1-8B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    answerer = transformers.pipeline(
        "text-generation",
        model=model_name,
        model_kwargs={"torch_dtype": torch.float16},
        device_map="cuda:0",
        pad_token_id = tokenizer.eos_token_id
    )
    num_correct=0
    total_num=0
    pbar=tqdm(annots)
    client = OpenAI(api_key=openai_key)
    genai.configure(api_key=gemini_key)
    gemini_model = "gemini-2.0-flash"
    graph_generator = genai.GenerativeModel(model_name=gemini_model,generation_config={
    "temperature": 0.2,
    "top_p": 0.1,
    "top_k": 64,
    "max_output_tokens": 8192,
    "response_mime_type": "text/plain",
    })
    caption_generator = genai.GenerativeModel(model_name=gemini_model)
    q_types=defaultdict(lambda:[0,0])
    
    # for a in genai.list_files():
    #     genai.delete_file(a.name)
    for idx,annot in enumerate(pbar):
        if idx==100:
            break
        q_id = str(annot['question_id'])
        question = annot['question']
        choices = annot['choices']
        video_path = annot['video_path']
        correct_answer = annot['answer']
        q_type = annot['q_type']
        q_types[q_type][1]+=1
        choices_str = ''
        for i,c in zip('ABCDE',choices):
            choices_str+=f'{i}. {c}. '
        if q_id in save_results:
            total_num+=1
            is_correct = int(int(save_results[q_id])==correct_answer)
            num_correct+=is_correct
            q_types[q_type][0]+=is_correct
            message = f"Acc: {num_correct/total_num*100:.2f} "
            for q_type,(correct,type_num) in q_types.items():
                message+=f'{q_type}: {correct*100/type_num:.2f} ' 
            pbar.set_description(message)
            continue
        generate_caption_success = False
        for i in range(3):
            try:
                caption = get_caption(idx,answerer,question,choices_str,caption_generator,video_path)
                generate_caption_success=True
                break
            except Exception as e:
                print(e)
        assert generate_caption_success
        generate_graph_success = False
        for i in range(3):
            try:
                graph = get_graph(question,choices_str,graph_generator,caption)
                EventGraph(graph, question, choices)
                generate_graph_success = True
                break
            except Exception as e:
                print(e)
                traceback.print_exc()
                time.sleep(5)
        assert generate_graph_success

        run_code_success = False
        for i in range(5):
            code = get_code(question,choices_str,graph,caption_generator)
            code = format_code(code)
            try:
                exec(code,globals())
                answer,info,event_graph = execute_command(graph, caption, question, choices, caption_generator, graph_generator, (client, (tokenizer,answerer)), video_path)
                chosen_answer = extract_answer(question,choices,answer,tokenizer,answerer)
                chosen_idx = "abcde".index(chosen_answer.lower())
                model_pred = choices[chosen_idx]
                is_correct = int(chosen_idx==correct_answer)
                run_code_success=True
                
                break
            except Exception as e1:
                print("Caught an exception", e1)
                if 'list index' in str(e1):
                    print(chosen_answer,answer,chosen_idx)
                traceback.print_exc()
                time.sleep(5)
        assert run_code_success
        q_types[q_type][0]+=is_correct
        answer_test_result = len(info)!=0 and 'error' not in info and run_test_answer_gpt(question+choices_str, model_pred, info, client)
        if not answer_test_result:
            video_qa_result = run_video_qa_with(caption_generator, video_path, f"You will be given a video and a question. Answer the question with information from the video. You should return a single letter as your choice. Do not return anything else except your answer. Question: {choices_str}. ",temp_clip_path="./temp/")
            chosen_answer_video_qa = video_qa_result[0] if video_qa_result is not None else chosen_answer
            chosen_idx_video_qa = "abcde".index(chosen_answer_video_qa.lower())
            is_correct_video_qa = int(chosen_idx_video_qa==correct_answer)

            num_correct+=is_correct_video_qa

            chosen_answer = chosen_idx_video_qa
            chosen_answer = "abcde".index(chosen_answer_video_qa.lower())
            chosen_idx = chosen_idx_video_qa
            q_types[q_type][0]+=is_correct_video_qa
            q_types[q_type][0]-=is_correct
        else:
            num_correct+=is_correct
        save_results[q_id] = chosen_idx
        json.dump(save_results,open(save_file,'w+'))
        total_num+=1
        formatted_qa = format_qa(question, answer, (answerer, tokenizer))
        message = f"Acc: {num_correct/total_num*100:.2f} "
        for q_type,(correct,type_num) in q_types.items():
            message+=f'{q_type}: {correct*100/type_num:.2f} ' 
        pbar.set_description(message)

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--annot-path", type=str, required=True, help='Path to formatted annotation')
    parser.add_argument("--gemini-key", type=str, required=True, help='Key for Gemini model')
    parser.add_argument("--openai-key", type=str, required=True, help='Key for openai chatgpt')
    parser.add_argument("--save-file", type=str, required=True, help='Directory to save the inference results')
    
    args = parser.parse_args()

    annots = json.load(open(args.annot_path,'r'))
    gemini_key = args.gemini_key
    openai_key = args.openai_key
    random.Random(100).shuffle(annots)
    main(annots,gemini_key,openai_key,args.save_file)