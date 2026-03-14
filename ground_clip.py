import torch

import torch.nn.functional as F
import numpy as np
import subprocess
import os
import json
from moviepy.video.io.VideoFileClip import VideoFileClip
import random
import shutil
def load_jsonl(filename):
    with open(filename, "r") as f:
        return [json.loads(l.strip("\n")) for l in f.readlines()]

class CGDETRPredictor:
    def __init__(self, ckpt_path, clip_model_name_or_path="ViT-B/32", device="cuda"):
        self.clip_len = 2  # seconds
        self.device = device
        print("Loading feature extractors...")
        self.feature_extractor = ClipFeatureExtractor(
            framerate=1/self.clip_len, size=224, centercrop=True,
            model_name_or_path=clip_model_name_or_path, device=device
        )
        print("Loading trained CG-DETR model...")
        self.model = build_inference_model(ckpt_path).to(self.device)

    @torch.no_grad()
    def localize_moment(self, video_path, query_list):
        """
        Args:
            video_path: str, path to the video file
            query_list: List[str], each str is a query for this video
        """
        # construct model inputs
        n_query = len(query_list)
        video_feats = self.feature_extractor.encode_video(video_path)
        video_feats = F.normalize(video_feats, dim=-1, eps=1e-5)
        n_frames = len(video_feats)
        # add tef
        tef_st = torch.arange(0, n_frames, 1.0) / n_frames
        tef_ed = tef_st + 1.0 / n_frames
        tef = torch.stack([tef_st, tef_ed], dim=1).to(self.device)  # (n_frames, 2)
        video_feats = torch.cat([video_feats, tef], dim=1)
        assert n_frames <= 75, "The positional embedding of this pretrained CGDETR only support video up " \
                               "to 150 secs (i.e., 75 2-sec clips) in length"
        video_feats = video_feats.unsqueeze(0).repeat(n_query, 1, 1)  # (#text, T, d)
        video_mask = torch.ones(n_query, n_frames).to(self.device)
        query_feats = self.feature_extractor.encode_text(query_list)  # #text * (L, d)
        query_feats, query_mask = pad_sequences_1d(
            query_feats, dtype=torch.float32, device=self.device, fixed_length=None)
        query_feats = F.normalize(query_feats, dim=-1, eps=1e-5)
        model_inputs = dict(
            src_vid=video_feats,
            src_vid_mask=video_mask,
            src_txt=query_feats,
            src_txt_mask=query_mask,
            vid=None,
            qid=None
        )

        # decode outputs
        outputs = self.model(**model_inputs)
        # #moment_queries refers to the positional embeddings in CGDETR's decoder, not the input text query
        prob = F.softmax(outputs["pred_logits"], -1)  # (batch_size, #moment_queries=10, #classes=2)
        scores = prob[..., 0]  # * (batch_size, #moment_queries)  foreground label is 0, we directly take it
        pred_spans = outputs["pred_spans"]  # (bsz, #moment_queries, 2)
        _saliency_scores = outputs["saliency_scores"].half()  # (bsz, L)
        saliency_scores = []
        valid_vid_lengths = model_inputs["src_vid_mask"].sum(1).cpu().tolist()
        for j in range(len(valid_vid_lengths)):
            _score = _saliency_scores[j, :int(valid_vid_lengths[j])].tolist()
            _score = [round(e, 4) for e in _score]
            saliency_scores.append(_score)

        # compose predictions
        predictions = []
        video_duration = n_frames * self.clip_len
        for idx, (spans, score) in enumerate(zip(pred_spans.cpu(), scores.cpu())):
            spans = span_cxw_to_xx(spans) * video_duration
            # # (#queries, 3), [st(float), ed(float), score(float)]
            cur_ranked_preds = torch.cat([spans, score[:, None]], dim=1).tolist()
            cur_ranked_preds = sorted(cur_ranked_preds, key=lambda x: x[2], reverse=True)
            cur_ranked_preds = [[float(f"{e:.4f}") for e in row] for row in cur_ranked_preds]
            cur_query_pred = dict(
                query=query_list[idx],  # str
                vid=video_path,
                pred_relevant_windows=cur_ranked_preds,  # List([st(float), ed(float), score(float)])
                pred_saliency_scores=saliency_scores[idx]  # List(float), len==n_frames, scores for each frame
            )
            predictions.append(cur_query_pred)

        return predictions

def run_example():

    '''
    1) If you want to use the custom data, leave the url empty
    '''
    youtube_url = ''
    vid_st_sec, vid_ed_sec = 0.0, 0.0
    desired_query = ''

    '''
    2) If you want to run with a video from youtube, please enter the youtube_url, [st, ed] in seconds, and custom query
    # Maximum duration is 150 secs or lower. Recommend to use less than 150 secs.
    youtube_url = 'https://www.youtube.com/watch?v=geklhsKfw7I'
    vid_st_sec, vid_ed_sec = 60.0, 205.0
    desired_query = 'Girls having fun out side shop'
    '''
    # youtube_url = 'https://www.youtube.com/watch?v=geklhsKfw7I'
    # vid_st_sec, vid_ed_sec = 60.0, 205.0
    # desired_query = 'Girls having fun out side shop'


    # load example data
    from CGDETR.utils.basic_utils import load_jsonl

    if youtube_url != '':
        # vid = info['vid'] # "vid": "NUsG9BgSes0_210.0_360.0"
        queries = []
        queries.append({})
        file_name = youtube_url.split('/')[-1][8:] + '_' + str(vid_st_sec) + '_' + str(vid_ed_sec) + '.mp4'
        if os.path.exists(os.path.join('run_on_video/example', file_name)):
            video_path = os.path.join('run_on_video/example', file_name)
            queries[0]['query'] = desired_query
        else:
            try:
                yt = YouTube(youtube_url)
                stream = yt.streams.get_highest_resolution()
                video_path = os.path.join('./run_on_video/example', file_name)
                stream.download(output_path='./run_on_video/example', filename=file_name)
            except:
                print('Error downloading video')
                exit(1)



        with VideoFileClip(video_path) as video:
            new = video.subclip(vid_st_sec, vid_ed_sec)
            new.write_videofile(video_path, audio_codec='aac')


        queries[0]['query'] = 'A woman is talking to a camera.'
    else:
        video_path = "run_on_video/example/RoripwjYFp8_60.0_210.0.mp4"
        query_path = "run_on_video/example/queries.jsonl"
        queries = load_jsonl(query_path)
    query_text_list = [e["query"] for e in queries]
    ckpt_path = "run_on_video/CLIP_ckpt/qvhighlights_onlyCLIP/model_best.ckpt"

    # run predictions
    print("Build models...")
    clip_model_name_or_path = "ViT-B/32"
    # clip_model_name_or_path = "tmp/ViT-B-32.pt"
    cg_detr_predictor = CGDETRPredictor(
        ckpt_path=ckpt_path,
        clip_model_name_or_path=clip_model_name_or_path,
        device="cuda"
    )
    
    video_fn_to_path = dict()
    raw_videos = "/dvmm-filer3a/users/junzhang/projects/enter/dataset/nextqa/raw_video/NExTVideo/"
    for video_dir in os.listdir(raw_videos):
        for video_fn in os.listdir(f"{raw_videos}{video_dir}"):
            video_fn_to_path[".".join(video_fn.split(".")[:-1])] = f"{raw_videos}/{video_dir}/{video_fn}"
    
    data_dir = "/dvmm-filer3a/users/junzhang/projects/enter/gemini/graphs/val_500_base_prompt/"
    all_cached_data = os.listdir(data_dir)
    num_data = 0
    for cache_data_fn in all_cached_data:
        for data_idx, data in enumerate(json.load(open(f'{data_dir}{cache_data_fn}','r'))):
            video_path = video_fn_to_path[str(data['video_id'])]
            event_graph = EventGraph(data['graph'],question="what?",possible_answers='things')
            nodes = list(event_graph.iterate_nodes())
            random.shuffle(nodes)
            result_dir = f"inference/{data_idx}"
            os.makedirs(result_dir,exist_ok=True)
            shutil.copyfile(video_path,result_dir+'/original_video.mp4')
            for idx,e in enumerate(nodes):
                if len(e.description)>0:
                    result_dir = f"inference/{data_idx}/{num_data}/"
                    os.makedirs(result_dir,exist_ok=True)
                    
                    predictions = cg_detr_predictor.localize_moment(
                        video_path=video_path, query_list=[e.description])
                    pred = predictions[0]['pred_relevant_windows']
                    pred.sort(key=lambda x:x[-1])
                    best_window = pred[-1]
                    start,end,score = best_window
                    clip = VideoFileClip(video_path)
                    clip = clip.subclip(max(start,0),min(end,clip.duration))
                    clip.write_videofile(f"{result_dir}/clip.mp4", codec="libx264", audio_codec="aac")
                    with open(f"{result_dir}/description.txt",'w+') as out_file:
                        print(e.description,file=out_file)
                    num_data+=1
                if idx>5:
                    break

            num_data+=1
def build_cgdetr_predictor():
    ckpt_path = "CGDETR/run_on_video/CLIP_ckpt/qvhighlights_onlyCLIP/model_best.ckpt"
    # run predictions
    print("Build models...")
    clip_model_name_or_path = "ViT-B/32"
    # clip_model_name_or_path = "tmp/ViT-B-32.pt"
    cg_detr_predictor = CGDETRPredictor(
        ckpt_path=ckpt_path,
        clip_model_name_or_path=clip_model_name_or_path,
        device="cuda"
    )
    return cg_detr_predictor
def ground_event(model,event,video_path):
    model, tokenizer = model
    
    max_num_frames = 512
    generation_config = dict(
        do_sample=False,
        temperature=0.0,
        max_new_tokens=1024,
        top_p=0.1,
        num_beams=1
    )

    pre_prompt = "Please find the visual event described by a sentence in the video, determining its starting and ending times. The format should be: 'The event happens in the start time - end time'. For example, The event 'person turn a light on' happens in the 24.3 - 30.4 seonds. Now I will give you the textual sentence: "
    post_prompt = "Please return its start time and end time."

    model_device = str(model.device.index)
    question = f"{pre_prompt}\nQuestion: {event}{post_prompt}"
    output1 = model.chat(video_path=video_path, tokenizer=tokenizer, user_prompt=question, return_history=True, max_num_frames=max_num_frames, generation_config=generation_config)

    return output1

def build_videochat():
    from transformers import AutoModel, AutoTokenizer
    # model setting
    model_path = 'OpenGVLab/VideoChat-Flash-Qwen2-7B_res448'

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True).half().to("cuda:0")
    image_processor = model.get_vision_tower().image_processor

    mm_llm_compress = False # use the global compress or not
    if mm_llm_compress:
        model.config.mm_llm_compress = True
        model.config.llm_compress_type = "uniform0_attention"
        model.config.llm_compress_layer_list = [4, 18]
        model.config.llm_image_token_ratio_list = [1, 0.75, 0.25]
    else:
        model.config.mm_llm_compress = False
    return model,tokenizer
if __name__ == "__main__":
    from transformers import AutoModel, AutoTokenizer
    # model setting
    model_path = 'OpenGVLab/VideoChat-Flash-Qwen2-7B_res448'

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True).half().cuda()
    image_processor = model.get_vision_tower().image_processor

    mm_llm_compress = False # use the global compress or not
    if mm_llm_compress:
        model.config.mm_llm_compress = True
        model.config.llm_compress_type = "uniform0_attention"
        model.config.llm_compress_layer_list = [4, 18]
        model.config.llm_image_token_ratio_list = [1, 0.75, 0.25]
    else:
        model.config.mm_llm_compress = False

    # evaluation setting

    max_num_frames = 512
    generation_config = dict(
        do_sample=False,
        temperature=0.0,
        max_new_tokens=1024,
        top_p=0.1,
        num_beams=1
    )

    pre_prompt = "Please find the visual event described by a sentence in the video, determining its starting and ending times. The format should be: 'The event happens in the start time - end time'. For example, The event 'person turn a light on' happens in the 24.3 - 30.4 seonds. Now I will give you the textual sentence: "
    post_prompt = "Please return its start time and end time."

    question = 'The shirtless man moved his body in front of the woman with the white headscarf to entertain her.'

    question = f"{pre_prompt}\nQuestion: {question}{post_prompt}"

    video_path = '/dvmm-filer3a/users/junzhang/projects/enter/dataset/nextqa/raw_video/NExTVideo//1021/4784858772.mp4'

    output1, chat_history = model.chat(video_path=video_path, tokenizer=tokenizer, user_prompt=question, return_history=True, max_num_frames=max_num_frames, generation_config=generation_config)

    print(output1)
