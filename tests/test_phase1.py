import unittest
import torch
import numpy as np
from PIL import Image
from src.data.preprocessing import letterbox
from src.inference.pcb1_inspector import route, PCB1Inspector
from src.models.classifier import PartialResNet18
from src.models.unet import filter_mask, LightweightUNet
from src.training.train_unet import BalancedPCBBatchSampler, segmentation_loss


class PhaseOne(unittest.TestCase):
    def test_routes(self):
        for label,n,expected in [(None,None,'REVIEW'),(0,0,'PASS'),(0,30,'REVIEW'),(1,0,'FAIL'),(1,30,'FAIL')]:
            self.assertEqual(route(label,n)[0],expected)

    def test_padding(self):
        x=np.asarray(letterbox(Image.new('L',(512,390),255),is_mask=True))
        self.assertEqual(int(x.sum()),512*390*255)
        self.assertTrue((x[61:451]==255).all())

    def test_filter(self):
        p=np.zeros((50,50),dtype=np.float32)
        p[1,1:30]=.9
        p[5,1:31]=.2
        self.assertEqual(int(filter_mask(p).sum()),30)

    def test_networks(self):
        torch.set_num_threads(1)
        net=PartialResNet18()
        self.assertEqual(sum(p.numel() for p in net.parameters() if p.requires_grad),8394754)
        net.train()
        self.assertFalse(net.backbone.bn1.training)
        with torch.no_grad():
            x=torch.zeros(1,3,64,64)
            self.assertEqual(tuple(net(x).shape),(1,2))
            self.assertEqual(tuple(LightweightUNet().eval()(x).shape),(1,1,64,64))

    def test_sampling_and_loss(self):
        batches=list(BalancedPCBBatchSampler([0]*482+[1]*48))
        self.assertEqual(len(batches),81)
        self.assertTrue(all(sum(i>=482 for i in b)==2 for b in batches))
        x=torch.zeros(2,1,512,512)
        self.assertTrue(torch.isfinite(segmentation_loss(x,x)[0]))

    def test_uncertain(self):
        engine=PCB1Inspector.__new__(PCB1Inspector)
        engine.templates=(np.zeros((5,5),np.uint8),)*2
        engine.threshold=.01
        info,mask=engine.predict(Image.new('RGB',(512,390)))
        self.assertEqual(info['decision'],'REVIEW')
        self.assertIsNone(mask)
