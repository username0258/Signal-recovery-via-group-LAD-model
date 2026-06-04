%生成原图组图
clc; 
close all; clear;
addpath('image');

%  Original image

 u0 = im2double(imread('circles.png'));
 u0 = imresize(u0,1/2); 

 v1 = im2double(imread('superposition.png'));
 u1 = rgb2gray(v1);
 u1 = imresize(u1,25/64); 

 u2 = im2double(imread('cameraman3.bmp'));
 u2 = imresize(u2,25/64);

 v3 = im2double(imread('house4.png'));
 u3 = rgb2gray(v3);
 u3 = imresize(u3,25/64);

 u4 = im2double(imread('lena.jpg'));
 u4 = imresize(u4,25/128);

 v5 = im2double(imread('peppers3.png'));
 u5 = rgb2gray(v5);
 u5 = imresize(u5,25/128); 


subplot(2,3,1);
imshow(u0); 
title('circles')

subplot(2,3,2);
imshow(u1); 
title('superposition');  

subplot(2,3,3);
imshow(u2); 
title('cameraman','Position');  

subplot(2,3,4);
imshow(u4); 
title('lena');  

subplot(2,3,5);
imshow(u5); 
title('peppers');  

subplot(2,3,6);
imshow(u3); 
title('house');  
