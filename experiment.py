"""Small reproducible grayscale denoising experiment; synthetic data only."""
import argparse, json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.nn import functional as F

class DnCNN(nn.Module):
    def __init__(self, width=24, depth=5):
        super().__init__()
        layers=[nn.Conv2d(1,width,3,padding=1),nn.ReLU()]
        for _ in range(depth-2):
            layers += [nn.Conv2d(width,width,3,padding=1),nn.ReLU()]
        layers += [nn.Conv2d(width,1,3,padding=1)]
        self.net=nn.Sequential(*layers)
    def forward(self,x):
        return x-self.net(x)

def images(n,seed,size=32):
    rng=np.random.default_rng(seed); result=[]
    for _ in range(n):
        im=Image.new('L',(size,size),int(rng.integers(20,100))); d=ImageDraw.Draw(im)
        for _ in range(7):
            x,y=sorted(rng.integers(0,size,2)),sorted(rng.integers(0,size,2))
            box=(int(x[0]),int(y[0]),int(x[1]),int(y[1]))
            getattr(d,'ellipse' if rng.random()<.5 else 'rectangle')(box,fill=int(rng.integers(80,255)))
        result.append(np.asarray(im,dtype=np.float32)/255)
    return torch.from_numpy(np.stack(result))[:,None]

def noise(x,sigma,seed):
    g=torch.Generator().manual_seed(seed)
    return x+torch.randn(x.shape,generator=g)*sigma/255

def metrics(pred,target):
    pred=pred.clamp(0,1); mse=(pred-target).square().mean((1,2,3))
    mu=F.avg_pool2d(pred,7,1); mt=F.avg_pool2d(target,7,1)
    vp=F.avg_pool2d(pred.square(),7,1)-mu.square()
    vt=F.avg_pool2d(target.square(),7,1)-mt.square()
    cov=F.avg_pool2d(pred*target,7,1)-mu*mt
    ssim=((2*mu*mt+.01**2)*(2*cov+.03**2)/((mu.square()+mt.square()+.01**2)*(vp+vt+.03**2))).mean()
    return {'psnr_db':float((-10*mse.clamp_min(1e-12).log10()).mean()),'ssim_box7':float(ssim)}

def main():
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=15);p.add_argument('--output',default='results');p.add_argument('--predict');p.add_argument('--checkpoint');a=p.parse_args()
    torch.set_num_threads(4);torch.manual_seed(42);out=Path(a.output);out.mkdir(exist_ok=True,parents=True);model=DnCNN()
    if a.predict:
        if not a.checkpoint: p.error('--predict requires --checkpoint')
        model.load_state_dict(torch.load(a.checkpoint,map_location='cpu'));model.eval()
        x=torch.tensor(np.asarray(Image.open(a.predict).convert('L'),dtype=np.float32)/255)[None,None]
        with torch.no_grad(): y=model(x).clamp(0,1)
        Image.fromarray((y[0,0].numpy()*255).astype('uint8')).save(out/'denoised.png');return
    train=images(256,1);val=images(32,2);test=images(64,3);opt=torch.optim.Adam(model.parameters(),lr=.001);history=[];best=float('inf')
    for epoch in range(a.epochs):
        model.train();losses=[]
        for batch in torch.randperm(len(train)).split(32):
            clean=train[batch]; noisy=clean+torch.randn_like(clean)*25/255
            loss=F.mse_loss(model(noisy),clean);opt.zero_grad();loss.backward();opt.step();losses.append(loss.item())
        model.eval()
        with torch.no_grad(): vl=F.mse_loss(model(noise(val,25,100)),val).item()
        history.append({'epoch':epoch+1,'train_mse':sum(losses)/len(losses),'val_mse':vl})
        if vl<best: best=vl;torch.save(model.state_dict(),out/'model.pt')
    model.load_state_dict(torch.load(out/'model.pt',map_location='cpu'));model.eval();rows=[]
    with torch.no_grad():
        for sigma in [15,25,50]:
            noisy=noise(test,sigma,101);blur=F.avg_pool2d(F.pad(noisy,(1,1,1,1),mode='reflect'),3,1);pred=model(noisy)
            for name,y in [('noisy',noisy),('mean_filter',blur),('dncnn_small',pred)]: rows.append({'sigma':sigma,'method':name,**metrics(y,test)})
            if sigma==25:
                panels=torch.cat([test[:4],noisy[:4].clamp(0,1),blur[:4].clamp(0,1),pred[:4].clamp(0,1)],dim=3)
                grid=torch.cat(list(panels[:,0]),dim=0).numpy()
                Image.fromarray((grid*255).astype('uint8')).resize((768,768)).save(out/'comparison.png')
    report={'seed':42,'data':'independent synthetic shapes; train=256 val=32 test=64','training_sigma':25,'selection':'minimum validation MSE','history':history,'test_metrics':rows}
    (out/'metrics.json').write_text(json.dumps(report,indent=2));print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
