% MATLAB Script - 不同稀疏度下算法恢复效果对比
% 可直接运行，已修复所有错误
clear all
close all
clc

%% ~~~~~~~ 公共参数 ~~~~~~~ %%
m = 256;
n = 1024;
% 稀疏度向量（和XTicklabel对应） 
s = [8,16,32,48,64,80,96,112,128,160,192,224,256]; 
opt_x = 'randn';
opt_matrix = 'randn';
lambda1 = 0.01;
lambda2 = 0.9;
g_num = 128;      % 分组数 d
g_len = round(n/g_num); % 每组元素数 k0
sigma = 0.01;

opts.tol = 1e-4; 
opts.max_iter = 200;
opts.gamma = 1.2;
opts.mu1 = 1.2;
opts.eta = sigma*(sqrt(g_len)+sqrt(2*log(g_num*m))); 
opts.g_num = g_num;

%% ~~~~~~~ 主程序 ~~~~~~~ %%
d = 100; % 随机试验次数
num_s = length(s);

% 预分配内存
avgError1 = zeros(num_s, 1);
avgError2 = zeros(num_s, 1);
% 绘制误差条用
error_data1 = zeros(num_s, d);
error_data2 = zeros(num_s, d);
% 用于保存所有实验的相对误差（绘制直方图用）
all_error1 = [];
all_error2 = [];
% RMSE 相关
avgRMSE1 = zeros(num_s, 1);
avgRMSE2 = zeros(num_s, 1);
rmse1_all = zeros(num_s, d);
rmse2_all = zeros(num_s, d);

for k = 1 : num_s
    si = s(k); 
    fprintf('正在处理稀疏度 s = %d ...\n', si);
    
    for j = 1 : d
        % 生成测量矩阵Phi与稀疏信号x
        [Phi,x] = Phi1_x(m, n, si, g_len, opt_x, opt_matrix);
        x_original = x;
        A = Phi;
        y = A*x + normrnd(0, 0.01, m, 1);
        
        % 生成分组下标 G
        for i = 1 : g_num
            G{i} = (i-1)*g_len + 1 : i*g_len;
        end
        
        % 构造 A1, y1
        y1 = [y; zeros(n,1)];    % (m+n)×1
        A1 = [A; lambda1*eye(n)];% (m+n)×n

        % ========== 调用 GroupL1LAD ==========
        At1 = opts.gamma*A'*A + lambda1^2*eye(n);
        opts.rho1 = max(abs(eig(At1))) + 1;
        [b1,obj1,iter1,residual1,time1] = GroupL1LAD(A1,y1,G,opts,x_original);
        
        % 相对误差
        err1 = norm(b1 - x_original) / norm(x_original);
        error_data1(k,j) = err1;
        avgError1(k) = avgError1(k) + err1;
        all_error1 = [all_error1; err1]; % 收集所有误差

        % RMSE
        rmse1 = sqrt(mean((b1 - x_original).^2));
        rmse1_all(k,j) = rmse1;
        avgRMSE1(k) = avgRMSE1(k) + rmse1;

        % ========== 调用 SGLAD ==========
        At2 = opts.mu1*A'*A + lambda1^2*eye(n);
        opts.rho2 = max(abs(eig(At2))) + 1;
        [b2,obj2,iter2,residual2,time2] = SGLAD(A1,y1,lambda2,x_original,G,opts);

        % 相对误差
        err2 = norm(b2 - x_original) / norm(x_original);
        error_data2(k,j) = err2;
        avgError2(k) = avgError2(k) + err2;
        all_error2 = [all_error2; err2]; % 收集所有误差

                % RMSE
        rmse2 = sqrt(mean((b2 - x_original).^2));
        rmse2_all(k,j) = rmse2;
        avgRMSE2(k) = avgRMSE2(k) + rmse2;
    end
end 

% 求平均与标准差
avgError1 = avgError1/d;
avgError2 = avgError2/d;
stdError1 = std(error_data1, 0, 2);
stdError2 = std(error_data2, 0, 2);

avgRMSE1 = avgRMSE1 / d;
avgRMSE2 = avgRMSE2 / d;
stdRMSE1 = std(rmse1_all, 0, 2);
stdRMSE2 = std(rmse2_all, 0, 2);

%% ~~~~~~~ 打印 RMSE 结果表格 ~~~~~~~ %%
fprintf('\n===================================================\n');
fprintf('               RMSE 结果 (均值 ± 标准差)           \n');
fprintf('===================================================\n');
fprintf(' s\tGroupL1-LAD RMSE\t\tSGLAD RMSE\n');
fprintf('---------------------------------------------------\n');
for k = 1:num_s
    fprintf('%3d\t%.4f ± %.4f\t\t%.4f ± %.4f\n', ...
        s(k), avgRMSE1(k), stdRMSE1(k), avgRMSE2(k), stdRMSE2(k));
end
fprintf('===================================================\n');

%% ~~~~~~~ 绘图1：不同稀疏度相对误差曲线（带误差棒） ~~~~~~~ %%    
figure('Color','w');
x_axis = 1:num_s;

plot(x_axis, avgError1, '-*b', 'LineWidth',1.5,'MarkerSize',6);
hold on
plot(x_axis, avgError2, '-or', 'LineWidth',1.5,'MarkerSize',6);

% 误差棒
errorbar(x_axis, avgError1, stdError1, 'b','LineStyle','none');
errorbar(x_axis, avgError2, stdError2, 'r','LineStyle','none');

xlabel('s');
ylabel('Relative error of recovery');
set(gca,'XTick',x_axis);
set(gca,'XTicklabel',{'1','2','4','6','8','10','12','14','16','20','24','28','32'});
h = legend('$GroupL_{1}LAD$','$SGLAD$');
set(h,'Interpreter','latex','FontSize',11);
grid off;
hold off;

%% ~~~~~~~ 绘图2：所有实验相对误差分布直方图~~~~~~~ %%
figure('Color','w');
histogram(all_error1, 'BinWidth', 0.005, 'FaceColor', 'b', 'FaceAlpha', 0.6);
hold on;
histogram(all_error2, 'BinWidth', 0.005, 'FaceColor', 'r', 'FaceAlpha', 0.4);
xlabel('Relative error (unitless)');
ylabel('Frequency');
legend('Group L₁-LAD', 'SGLAD', 'Location', 'best');
title('Distribution of relative errors over 100 independent runs');
grid on;
xlim([0, 0.15]); % 横坐标范围
hold off;