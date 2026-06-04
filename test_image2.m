% test_image.m
% for piecewise constant image with small coherence matrix 
clc; 
close all; clear;
addpath('image');

%% original image and signal %%

%  Original image

%  u0 = im2double(imread('cameraman3.bmp'));
%  u0 = imresize(u0,25/64);
%  [m,n] = size(u0);

%  v1 = im2double(imread('house4.png'));
%  u0 = rgb2gray(v1);
%  u0 = imresize(u0,25/64);
%  [m,n] = size(u0);

%  u0 = im2double(imread('lena.jpg'));
%  u0 = imresize(u0,25/128);
%  [m,n] = size(u0);

%  v1 = im2double(imread('peppers3.png'));
%  u0 = rgb2gray(v1);
%  u0 = imresize(u0,25/128); 
%  [m,n] = size(u0);

%  u0 = im2double(imread('text.png'));
%  u0 = imresize(u0,1/4);
%  [m,n] = size(u0);

%  v1 = im2double(imread('twocircle.bmp'));
%  u0 = rgb2gray(v1);
%  [m,n] = size(u0);
 
%  v1 = im2double(imread('superposition.png'));
%  u0 = rgb2gray(v1);
%  u0 = imresize(u0,25/64);
%  [m,n] = size(u0);

 u0 = im2double(imread('circles.png'));
 u0 = imresize(u0,8/25);
 [m,n] = size(u0);
  
 disp(m)
 disp(n)

%  generate original signal
   x0 = reshape(u0,m*n,1);
   N  = length(x0);
   M  = N/2;
  
%% initialize variables for test %%

% construct sensing matrix
matrixtype = 2; 
% 1 for Gaussian
% 2 for DCT
switch matrixtype 
    case 1
        A = normrnd(0,1,M,N); % Gaussian matrix
    case 2    
        % 初始化DCT矩阵
        A = zeros(M, N);
        % 构造DCT矩阵
        for k = 0:M-1
        % 计算DCT的核并应用于输入序列的假设单位元素  
           for j = 0:N-1  
               % 注意：MATLAB的索引从1开始，但DCT的公式从0开始  
               % 因此，我们需要对索引进行相应的调整  
               A(k+1, j+1) = cos(pi*(j+0.5)*(k)/N);  
           end  
        % 通常，DCT的第一个系数（对应于k=0）要除以sqrt(2)，但这里我们保持通用性  
        % 如果你需要遵循某些标准（如JPEG），你可能需要添加此步骤  
           if k == 0  
               A(k+1,:) = A(k+1,:) / sqrt(2);
           end  
        end
end 

% 参数
lambda1 = 0.01;
lambda2 = 1;
g_num = 2048; %分组数，g_num就是论文中的d
g_len = round(N/g_num); %每组里面元素的数量，g_len就是论文中的k0
sigma = 0.01;
% opts
opts.tol = 1e-5; 
opts.max_iter = 200;
opts.gamma = 5;
opts.mu1 = 1.2;
opts.eta = sigma*(sqrt(g_len)+sqrt(2*(log(g_num*M)))); %求η
opts.g_num = g_num; 

% SSIM window paramater
K = [0.05 0.05];
window = ones(8);
L = 1;

% 生成用于稀疏信号分组的下标集合，这里按照顺序分组
for i = 1 : g_num
  G{i} = (i-1)*g_len+1 : i*g_len;
end

repeat_times  = 100;      % 100次重复实验
PSNR_GL1_list = []; SSIM_GL1_list = [];
PSNR_SGLAD_list = []; SSIM_SGLAD_list = [];

fprintf('=========================================================\n');
fprintf('Table 3 结果（100次重复，mean ± SD）\n');
fprintf('=========================================================\n');
fprintf('Image\t\tGroup L1-LAD\t\t\tSGLAD\n');
fprintf('\t\tPSNR\t\tSSIM\t\tPSNR\t\tSSIM\n');
fprintf('=========================================================\n');


for rep = 1:repeat_times
    % 生成观测向量
    y0 = A*x0 + normrnd(0, sigma, M, 1); %y=Ax+ξ，即y=Xβ+ξ，A=X，x=β
    
    %% GroupL1LAD
    At1 = opts.gamma*A'*A + lambda1^2*eye(N);
    opts.rho1 = max(abs(eig(At1)))+1; %求ρ
    [xGL1LAD,obj1,iter1,residual1,time1] = GroupL1LAD(A,y0,G,opts,x0);
    err1 = norm(xGL1LAD - x0)/norm(x0);
    uGL1LAD = reshape(xGL1LAD,m,n);
    RMS1 = norm(abs(uGL1LAD)-abs(u0))/sqrt(m*n);
    PSNR_GL1 = psnr2(uGL1LAD,u0);
    SSIM_GL1 = ssim_index(uGL1LAD,u0,K,window,L);
    
    %% SGLAD
    At2 = opts.mu1*A'*A + lambda1^2*eye(N);
    opts.rho2 = max(abs(eig(At2)))+1; %求ρ
    [xSGLAD,obj2,iter2,residual2,time2] = SGLAD(A,y0,lambda2,x0,G,opts);
    err2 = norm(xSGLAD - x0)/norm(x0);
    uSGLAD = reshape(xSGLAD,m,n);
    RMS2 = norm(abs(uSGLAD)-abs(u0))/sqrt(m*n);
    PSNR_SGLAD = psnr2(uSGLAD,u0);
    SSIM_SGLAD = ssim_index(uSGLAD,u0,K,window,L);

    % 保存本次结果
    PSNR_GL1_list   = [PSNR_GL1_list; PSNR_GL1];
    SSIM_GL1_list   = [SSIM_GL1_list; SSIM_GL1];
    PSNR_SGLAD_list = [PSNR_SGLAD_list; PSNR_SGLAD];
    SSIM_SGLAD_list = [SSIM_SGLAD_list; SSIM_SGLAD];
end
    psnr_gl1_m   = mean(PSNR_GL1_list);
    ssim_gl1_m   = mean(SSIM_GL1_list);
    psnr_gl1_sd  = std(PSNR_GL1_list);
    ssim_gl1_sd  = std(SSIM_GL1_list);
    psnr_sglad_m = mean(PSNR_SGLAD_list);
    ssim_sglad_m = mean(SSIM_SGLAD_list);
    psnr_sglad_sd= std(PSNR_SGLAD_list);
    ssim_sglad_sd= std(SSIM_SGLAD_list);
    % ================= 命令行输出 =================
    fprintf('%-12s\t%4.2f±%4.2f\t%1.4f±%1.4f\t%4.2f±%4.2f\t%1.4f±%1.4f\n',...
    "circles",...
    psnr_gl1_m, psnr_gl1_sd,...
    ssim_gl1_m, ssim_gl1_sd,...
    psnr_sglad_m, psnr_sglad_sd,...
    ssim_sglad_m, ssim_sglad_sd);

