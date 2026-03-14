import time
import google.generativeai as genai
import cv2
from google.generativeai.types import HarmCategory, HarmBlockThreshold
import os
import json
import ast
# from moviepy.video.io.VideoFileClip import VideoFileClip
import torch
safety_settings={HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
                    HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
                    HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
                    HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE}
def get_vid_duration(filename):
    video = cv2.VideoCapture(filename)

    duration = video.get(cv2.CAP_PROP_POS_MSEC)
    frame_count = video.get(cv2.CAP_PROP_FRAME_COUNT)
    frame_rate = video.get(cv2.CAP_PROP_FPS)

    return frame_count/frame_rate

def upload_video(video_path):
    success=False
    video_fn = video_path.split('/')[-1]
    for x in genai.list_files():
        try:
            if x.display_name == video_fn:
                return x
        except Exception as e:
            print("failed to match video file name", e)
    for i in range(10):
        video_file = genai.upload_file(path=video_path)
        while video_file.state.name == "PROCESSING":
            time.sleep(10)
            video_file = genai.get_file(video_file.name)
        
        video_file = genai.get_file(video_file.name)
        if video_file.state.name != "FAILED":
            success = True
            break
        time.sleep(10)
        if success:
            break
    assert success
    return video_file

def generate_language(processor,language_model, messages):
    # input_text = processor.apply_chat_template(messages, add_generation_prompt=True)
    # inputs = processor(input_text, return_tensors="pt").to(processor.device)
    output = language_model(
        messages,
        max_new_tokens=256
    )
    answer = output[0]["generated_text"][-1]['content']
    return answer

def run_video_qa(model, video_path, question, idx,caches):
    if video_path in caches:
        return caches[idx]
    video_file = upload_video(video_path)
    response = model.generate_content([video_file,question],  
                safety_settings=safety_settings, request_options={"timeout": 600})
    caches[idx] = response.text
    json.dump(caches,open('cached_answers/run_video_qa.json','w+'))
    return caches[idx]

def run_video_qa_with_grounding(grounding_model, event_description, model, video_path, question, idx,caches):
    if idx in caches:
        return caches[idx]
    try:
        predictions = grounding_model.localize_moment(video_path=video_path, query_list=[event_description])
        pred = predictions[0]['pred_relevant_windows']
        pred.sort(key=lambda x:x[-1])
        best_window = pred[-1]
        start,end,score = best_window
        clip = VideoFileClip(video_path,verbose=False)
        clip = clip.subclip(max(start,0),min(end,clip.duration))
        clip.write_videofile("CGDETR/video_grounding_cache/clip.mp4", codec="libx264", audio_codec="aac",verbose=False,logger=None)
        time.sleep(1)
        video_file = upload_video('CGDETR/video_grounding_cache/clip.mp4')
        response = model.generate_content([video_file,question],  
                    safety_settings=safety_settings, request_options={"timeout": 600})   
        caches[idx] = response.text
    except Exception as e:
        video_file = upload_video(video_path)
        response = model.generate_content([video_file,question],  
                    safety_settings=safety_settings, request_options={"timeout": 600})
        caches[idx] = response.text

    json.dump(caches,open('cached_answers/run_video_qa_grounded_multi_clip.json','w+'))
    return caches[idx]
def is_overlapping(start1, end1, start2, end2):
    start1, end1 = min(start1, end1), max(start1, end1)
    start2, end2 = min(start2, end2), max(start2, end2)
    return max(start1, start2) <= min(end1, end2)
def detect_overlap(clip_windows):
    filtered_clips = []
    for idx,(start1,end1,_) in enumerate(clip_windows):
        remove=False
        for start2,end2,_ in clip_windows[idx+1:]+filtered_clips:
            if start1>=start2 and end1<=end2:
                remove=True
                break
        if remove:
            continue
        for start2,end2,_ in clip_windows[idx+1:]:
            if is_overlapping(start1,end1,start2,end2):
                start1,end1 = min(start1, start2), max(end1, end2)
        filtered_clips.append((start1,end1,_))
    return filtered_clips
def run_video_qa_with_multi_clip_grounding(grounding_model, retrieved_event_description, model, video_path, question, idx,caches,cached_video_qa_path,temp_clip_path):
    if idx in caches:
        return caches[idx]
    try:
        event_relations = []
        event_descriptions = []
        for key,val in retrieved_event_description.items():
            if isinstance(val,str):
                event_relations.append(key)
                event_descriptions.append(val)
            else:
                for v in val:
                    event_relations.append(key)
                    event_descriptions.append(v)
        
        predictions = grounding_model.localize_moment(video_path=video_path, query_list=event_descriptions)
        video = VideoFileClip(video_path,verbose=False)
        clip_windows = []
        for _,(predictions,relation,description) in enumerate(zip(predictions,event_relations,event_descriptions)):
            pred = predictions['pred_relevant_windows']
            pred.sort(key=lambda x:x[-1])
            best_window = pred[-1]
            start,end,score = best_window
            clip_windows.append((start,end,(relation,description)))
        filtered_clip_windows = detect_overlap(clip_windows)
        filtered_clip_windows.sort(key=lambda x:x[0])
        clips=[]
        for _,(start,end,(relation,description)) in enumerate(filtered_clip_windows):
            clip = video.subclip(max(start,0),min(end,video.duration))
            clip_save_path = f"{temp_clip_path}/{_}.mp4"
            clip.write_videofile(clip_save_path, codec="libx264", audio_codec="aac",verbose=False,logger=None)
            clips.append((clip_save_path,description))
        time.sleep(1)
        graph_inputs=[]
        video_files = []
        if len(retrieved_event_description) == 0 or "error" in retrieved_event_description or "Error" in retrieved_event_description or len(clips)==0:
            clips = [(video_path,'')]
        for clip_save_path,description in clips:
            video_file = upload_video(clip_save_path)
            graph_inputs.append(video_file)
            video_files.append(video_file)
            
        response = model.generate_content(graph_inputs+[question],safety_settings={HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
                    HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
                    HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
                    HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE})  
        caches[idx] = response.text
    except Exception as e:
        try:
            print('multimodal graph failed', e)
            video_file = upload_video(video_path)
            response = model.generate_content([video_file,question],safety_settings={HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
                    HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
                    HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
                    HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE})
            caches[idx] = response.text
        except Exception as e:
            print('direct qa failed', e)
            return None

    json.dump(caches,open(cached_video_qa_path,'w+'))
    return caches[idx]

def run_video_qa_with(model, video_path, question, temp_clip_path):

    try:
        video_file = upload_video(video_path)
            
        response = model.generate_content([video_file,question],safety_settings={HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
                    HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
                    HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
                    HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE})
    except Exception as e:
        try:
            print('multimodal graph failed', e)
            video_file = upload_video(video_path)
            response = model.generate_content([video_file,question],safety_settings={HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
                    HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
                    HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
                    HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE})
        except Exception as e:
            print('direct qa failed', e)
            return None
    return response.text
from collections import defaultdict

def getsubs(loc, s):
    substr = s[loc:]
    i = -1
    while(substr):
        yield substr
        substr = s[loc:i]
        i -= 1

def longestRepetitiveSubstring(r, minocc=3):
    if r is None or len(r)>=5000:
        return 'pattern'*1000, 10
    occ = defaultdict(int)
    # tally all occurrences of all substrings
    for i in range(len(r)):
        for sub in getsubs(i,r):
            occ[sub] += 1

    # filter out all substrings with fewer than minocc occurrences
    occ_minocc = [k for k,v in occ.items() if v >= minocc]

    if occ_minocc:
        maxkey =  max(occ_minocc, key=len)
        return maxkey, occ[maxkey]
    return '', 0

def get_cached_results(cache_file_path):    
    if os.path.exists(cache_file_path):
        cached_video_qa = json.load(open(cache_file_path,'r'))
    else:
        cached_video_qa=dict()
    return cached_video_qa

def answer_verify_gpt(question,answer,pred,client):
    messages=[{"role": "system","content": 
                            "You are an intelligent chatbot designed for evaluating the correctness of generative outputs for question-answer pairs. "
                            "Your task is to compare the predicted answer with the correct answer and determine if they match meaningfully. Here's how you can accomplish the task:"
                            "------"
                            "##INSTRUCTIONS: "
                            "- Focus on the meaningful match between the predicted answer and the correct answer.\n"
                            "- Consider synonyms or paraphrases as valid matches.\n"
                            "- Evaluate the correctness of the prediction compared to the answer."},
                    {"role": "user",
                        "content":
                        "Please evaluate the following video-based question-answer pair:\n\n"
                        f"Question: {question}\n"
                        f"Correct Answer: {answer}\n"
                        f"Predicted Answer: {pred}\n\n"
                        "Provide your evaluation only as a yes/no and score where the score is an integer value between 0 and 5, with 5 indicating the highest meaningful match. "
                        "Please generate the response in the form of a Python dictionary string with keys 'pred' and 'score', where value of 'pred' is  a string of 'yes' or 'no' and value of 'score' is in INTEGER, not STRING."
                        "DO NOT PROVIDE ANY OTHER OUTPUT TEXT OR EXPLANATION. Only provide the Python dictionary string. "
                        "For example, your response should look like this: {'pred': 'yes', 'score': 4.8}."}]
    response = client.chat.completions.create(
            model='gpt-3.5-turbo',
            # model='gpt-4-vision-preview',
            messages=messages)
    
    response_message = response.choices[0].message.content.strip().lower()
    response_dict = ast.literal_eval(response_message)
    
    score_match = response_dict['score']
    score = int(score_match)
    pred = response_dict['pred']
    is_correct = "yes" in pred.lower()
    return score,is_correct
def answer_verify(question,answer,pred,client):
    tokenizer,answerer=client
    messages=[{"role": "system","content": 
                            "You are an intelligent chatbot designed for evaluating the correctness of generative outputs for question-answer pairs. "
                            "Your task is to compare the predicted answer with the correct answer and determine if they match meaningfully. Here's how you can accomplish the task:"
                            "------"
                            "##INSTRUCTIONS: "
                            "- Focus on the meaningful match between the predicted answer and the correct answer.\n"
                            "- Consider synonyms or paraphrases as valid matches.\n"
                            "- Evaluate the correctness of the prediction compared to the answer."},
                    {"role": "user",
                        "content":
                        "Please evaluate the following video-based question-answer pair:\n\n"
                        f"Question: {question}\n"
                        f"Correct Answer: {answer}\n"
                        f"Predicted Answer: {pred}\n\n"
                        "Provide your evaluation only as a yes/no and score where the score is an integer value between 0 and 5, with 5 indicating the highest meaningful match. "
                        "Please generate the response in the form of a Python dictionary string with keys 'pred' and 'score', where value of 'pred' is  a string of 'yes' or 'no' and value of 'score' is in INTEGER, not STRING."
                        "DO NOT PROVIDE ANY OTHER OUTPUT TEXT OR EXPLANATION. Only provide the Python dictionary string. "
                        "For example, your response should look like this: {'pred': 'yes', 'score': 4.8}."}]
    response = generate_language(tokenizer,answerer, messages)
    response_dict = ast.literal_eval(response)
    
    score_match = response_dict['score']
    score = int(score_match)
    pred = response_dict['pred']
    is_correct = "yes" in pred.lower()
    return score,is_correct

def get_gemini_results(video_path, question, choices, idx, cached_gemini_answer,cached_gemini_answer_fn,model):
    if idx in cached_gemini_answer:
        return cached_gemini_answer[idx][0]
    video_file = upload_video(video_path)
    question_and_choices = question+''.join([f'{idx}. {c} 'for idx,c in zip('ABCDE',choices)])
    response = model.generate_content([video_file, f"You will be given a video and a question. Answer the question with information from the video. Return your answer in the form of a single letter only. Do not include anything else except for the single letter as your answer.\n\
                                                    Question: {question_and_choices}"],
                request_options={"timeout": 600},
                safety_settings={HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
                    HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
                    HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
                    HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE})
    
    try:
        model_response = response.text[0]
    except Exception:
        model_response = None
    cached_gemini_answer[idx]=model_response
    json.dump(cached_gemini_answer,open(cached_gemini_answer_fn,'w+'))
    return model_response

import numpy as np

def get_tIoU(loc, span):
    
    if span[0] == span[-1]:
        if loc[0] <= span[0] and span[0] <= loc[1]:
            return 0, 1
        else:
            return 0, 0
    
    span_u =  (min(loc[0], span[0]), max(loc[-1], span[-1]))
    span_i = (max(loc[0], span[0]), min(loc[-1], span[-1]))
    dis_i = (span_i[1] - span_i[0])
    if span_u[1] > span_u[0]:
        IoU = dis_i / (span_u[1] - span_u[0]) 
    else: 
        IoU = 0.0
    if span[-1] > span[0]:
        IoP = dis_i / (span[-1] - span[0]) 
    else:
        IoP = 0.0

    return IoU, IoP


def eval_ground(gt_ground, pred_ground, pred_qa=None, subset=None, gs=False):
    
    mIoU, mIoP = 0, 0
    cnt, cqt = 0, 0
    crt3, crt5 = 0, 0
    crtp3, crtp5 = 0, 0
    for vid, anno in gt_ground.items():
        for qid, locs in anno['location'].items():
            if not (f'{vid}_{qid}' in pred_ground):
                # print(vid, qid)
                continue
            if subset != None:
                # Non-Blind and Non-Sig QA subset
                if not (f'{vid}_{qid}' in subset):
                    continue
            max_tIoU, max_tIoP = 0, 0
            for loc in locs:
                span = pred_ground[f'{vid}_{qid}']
                # we need to multiply video duration if Gaussian
                if gs: span = np.round(np.asarray(span)*anno['duration'], 1)
                tIoU, tIoP = get_tIoU(loc, span)
                if tIoU > max_tIoU:
                    max_tIoU = tIoU
                if tIoP > max_tIoP:
                    max_tIoP = tIoP
            if max_tIoP >= 0.3:
                crtp3 += 1
                if  max_tIoP >= 0.5:
                    crtp5 += 1
                    kid = f'{vid}_{qid}'
                    
                    if pred_qa:
                        if pred_qa[kid]['answer'] == pred_qa[kid]['prediction']:
                            cqt+= 1
                            # print(kid)

            if max_tIoU >= 0.3:
                crt3 += 1
                if max_tIoU >= 0.5:
                    crt5 += 1
                    # if pred_qa:
                    #     if pred_qa[kid]['answer'] == pred_qa[kid]['prediction']:
                    #         print(kid)

            cnt += 1
            mIoU += max_tIoU
            mIoP += max_tIoP
    
    mIoU = mIoU /cnt * 100
    mIoP = mIoP/cnt * 100
    print('Acc&GQA mIoP TIoP@0.3 TIoP@0.5 mIoU TIoU@0.3 TIoU@0.5 ')
    print('{:.1f} \t {:.1f}\t {:.1f}\t {:.1f} \t {:.1f} \t {:.1f} \t {:.1f}'.format(cqt*1.0/cnt*100, mIoP,
          crtp3*1.0/cnt*100, crtp5*1.0/cnt*100, 
          mIoU, crt3*1.0/cnt*100, crt5*1.0/cnt*100))
    

# def ground_event(question, answer, video_path, grounding_model, answerer, question_id):
#     answerer,tokenizer = answerer
    
#     messages = [
#     {"role": "system", "content": "You will be given a question and its answer. You need to combine them into a single statement. For example: \n Question: What is the woman in purple doing? \n Answer: She is playing tennis. \n Response: The woman in purple is playing tennis. \n Question: Why is the man running? \n Answer: Because he is being chased by a dog. \n Response: The man is running because he is being chased by a dog. \n Question: How is the person in blue eating the steak? \n Answer: He is using a fork. \n Response: The person in blue is eating the steak using a fork."},
#     {"role": "user", "content": f"Question: {question} \n Answer: {answer} \n Response: "}
#     ]
#     with torch.no_grad():
#         answer = generate_language(tokenizer,answerer, messages)
#     predictions = grounding_model.localize_moment(video_path=video_path, query_list=[answer])
#     pred = predictions[0]['pred_relevant_windows']
#     pred.sort(key=lambda x:x[-1])
#     best_window = pred[-1]
#     start,end,score = best_window
#     return [start,end]

def format_qa(question, answer, answerer):
    answerer,tokenizer = answerer
    messages = [
    {"role": "system", "content": "You will be given a question and its answer. You need to combine them into a single statement. For example: \n Question: What is the woman in purple doing? \n Answer: She is playing tennis. \n Response: The woman in purple is playing tennis. \n Question: Why is the man running? \n Answer: Because he is being chased by a dog. \n Response: The man is running because he is being chased by a dog. \n Question: How is the person in blue eating the steak? \n Answer: He is using a fork. \n Response: The person in blue is eating the steak using a fork."},
    {"role": "user", "content": f"Question: {question} \n Answer: {answer} \n Response: "}
    ]
    with torch.no_grad():
        answer = generate_language(tokenizer,answerer, messages)
    return answer
        
def is_iterable(obj):
    try:
        iter(obj)
        return True
    except TypeError:
        return False

def format_code(code):
    code = code.strip('\n')
    code = code.strip('```')
    code = code.strip('\n')
    # code = code.strip('python')
    code = code[code.index('def execute'):]
    code = code.replace('range(graph_retry)',f'range(2)')
    code = code.replace('get_new_info(answer, info, graph, caption)', 'get_new_info(answer, info, graph, caption, video_path, i)')
    code = code.replace('select_answer(question, possible_answers, info, event_graph)', 'select_answer(question, possible_answers, info, event_graph, i)')
    code = code.replace('range(retry_answering)', f'range(3)')
    code = code.replace('get_caption(', 'get_caption(answerer')
    code = code.strip('\n')
    code = code.strip('```')
    return code