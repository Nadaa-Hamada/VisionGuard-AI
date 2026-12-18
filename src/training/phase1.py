"""Opt-in CPU reference training. A fresh output directory is mandatory."""
import argparse
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from src.data.preprocessing import detect_orientation_from_image, preprocess_image, letterbox
from src.inference.pcb1_inspector import templates
from src.models.classifier import PartialResNet18
from src.models.unet import LightweightUNet


class Boards(Dataset):
    def __init__(self, df, raw, pair, segmentation):
        self.df, self.raw, self.pair, self.seg = df,Path(raw),pair,segmentation

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row=self.df.iloc[i]
        with Image.open(self.raw/row.image) as im:
            rgb=im.convert("RGB")
        direction,_=detect_orientation_from_image(rgb,*self.pair)
        if direction=="Uncertain":
            raise ValueError(row.image)
        if direction=="Inverted":
            rgb=rgb.transpose(Image.Transpose.ROTATE_180)
        x=preprocess_image(rgb)
        if not self.seg:
            return x,int(row.binary_label)
        mask=Image.new("L",rgb.size)
        if row.binary_label:
            with Image.open(self.raw/row["mask"]) as im:
                mask=im.convert("L")
            if direction=="Inverted":
                mask=mask.transpose(Image.Transpose.ROTATE_180)
        return x,torch.tensor(np.asarray(letterbox(mask,is_mask=True))>0,dtype=torch.float32)[None]


def train(seg=False):
    from src.training.train_unet import BalancedPCBBatchSampler, segmentation_loss
    parser=argparse.ArgumentParser()
    for name in ("raw","checkpoints","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--split",type=Path,default=Path("data/processed/pcb1_v1"))
    args=parser.parse_args()
    tr,va=[pd.read_csv(args.split/f"{key}.csv") for key in ("train","validation")]
    if (len(tr),len(va))!=(530,132) or set(tr.image)&set(va.image):
        raise ValueError("Check the frozen PCB1 partitions")
    args.output.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(42)
    pair=templates(args.checkpoints)
    data,valid=[Boards(df,args.raw,pair,seg) for df in (tr,va)]
    if seg:
        model=LightweightUNet()
        sampler=BalancedPCBBatchSampler(tr.binary_label)
        loader=DataLoader(data,batch_sampler=sampler)
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    else:
        model=PartialResNet18(pretrained=True)
        loader=DataLoader(data,batch_size=16,shuffle=True,generator=torch.Generator().manual_seed(42))
        opt=torch.optim.AdamW([{"params":model.backbone.layer4.parameters(),"lr":.0001},
                               {"params":model.classifier.parameters(),"lr":.001}],weight_decay=.0001)
        criterion=torch.nn.CrossEntropyLoss(weight=torch.tensor([530/964,530/96]))
    best=-1
    for epoch in range(1,21 if seg else 31):
        if seg:
            sampler.epoch=epoch
        model.train()
        for x,y in loader:
            opt.zero_grad(set_to_none=True)
            logits=model(x)
            loss=segmentation_loss(logits,y)[0] if seg else criterion(logits,y)
            loss.backward()
            opt.step()
        model.eval()
        scores=[]
        with torch.inference_mode():
            for x,y in DataLoader(valid,batch_size=8):
                logits=model(x)
                if seg:
                    _,dice,pos=segmentation_loss(logits,y)
                    scores.extend(dice[pos].tolist())
                else:
                    scores.extend(logits.softmax(1)[:,1].tolist())
        metric=float(np.mean(scores) if seg else average_precision_score(va.binary_label,scores))
        print(epoch,metric,flush=True)
        if metric>best:
            best=metric
            torch.save(dict(epoch=epoch,model_state_dict=model.state_dict(),metric=metric),args.output/"best_model.pt")
