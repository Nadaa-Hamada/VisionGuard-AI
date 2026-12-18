"""Validate against the original 132 decisions and areas. Never loads the test split."""
from pathlib import Path
import argparse
import cv2
import pandas as pd
import torch
from src.inference.pcb1_inspector import PCB1Inspector, asset, CLS, SEG


def validate(checkpoints, raw, split):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    engine = PCB1Inspector(checkpoints)
    data = pd.read_csv(Path(split)/"validation.csv").set_index("image", verify_integrity=True)
    if data.binary_label.value_counts().to_dict() != {0:120,1:12} or len(data)!=132:
        raise ValueError("Unexpected validation partition")
    def read(version, name, label):
        df = pd.read_csv(asset(checkpoints,version,name)).set_index("image",verify_integrity=True)
        if set(df.index)!=set(data.index) or not df.loc[data.index,label].equals(data.binary_label):
            raise ValueError("Validation identities or labels changed")
        return df
    c = read(CLS,"verified_predictions.csv","label")
    u = read(SEG,"per_board.csv","binary_label")
    rows = []
    for image in data.index:
        result,_ = engine.predict(Path(raw)/image)
        rows.append((data.at[image,"binary_label"],result["decision"],
                     result["prediction"] != c.at[image,"prediction"],
                     result["mask_pixels"] != u.at[image,"predicted_px"]))
    df=pd.DataFrame(rows,columns=["label","decision","class_changed","area_changed"])
    print(pd.crosstab(df.label,df.decision))
    if df.class_changed.any() or df.area_changed.any():
        raise RuntimeError("Validation mismatch. Keep the original baseline unchanged.")
    print("132 decisions and mask areas matched.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoints",required=True)
    p.add_argument("--raw",required=True)
    p.add_argument("--split",default="data/processed/pcb1_v1")
    validate(**vars(p.parse_args()))
