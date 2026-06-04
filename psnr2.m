function p=psnr2(Img,RefImg)
%%%Img is input image of size [m,n]
[m,n]=size(Img);
persistent Ref_Save;
if nargin == 2
    Ref_Save = RefImg; 
end

varImg = norm(Img-Ref_Save,'fro')^2;

maximg = 255; %some else is max(Img(:))
p   = 10*log10(maximg^2*m*n/varImg);

end