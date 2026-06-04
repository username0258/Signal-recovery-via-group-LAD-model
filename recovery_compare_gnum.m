%%不同分组数下算法恢复效果对比

clear all
close all
clc

%%~~~~~~~公共参数~~~~~~~%%
  m = 256;
  n = 1024;
  s = 64;
  opt_x = 'randn';
  opt_matrix = 'randn';
  lambda1 = 0.01;
  lambda2 = 0.9;
  g_num = [0,16,32,64,128,256,512];
  sigma = 0.01;
  
  opts.tol = 1e-4; 
  opts.max_iter = 200;
  opts.gamma = 1.2;
  opts.mu1 = 1.2;


%%~~~~~~~主程序~~~~~~~%%
      
	%多次随机实验比较误差、时间和残差
    d = 100; %随机试验次数
    avgError1 = zeros(length(g_num),1); %用于保存不同分组数的误差
    avgError2 = zeros(length(g_num),1);
    
    for k = 2 : length(g_num)
        g_len = round(n/g_num(k));
        opts.eta = sigma*(sqrt(g_len)+sqrt(2*(log(g_num(k)*m)))); %求η
        opts.g_num = g_num(k);
        for j = 1 : d
            %生成所需要的测量矩阵Phi，s稀疏的信号x
	        [Phi,x] = Phi1_x(m, n, s, g_len, opt_x, opt_matrix);
            x_original = x;
	        A = Phi;
            y = A*x+normrnd(0, 0.01, m, 1); %生成观测向量。y=Ax+ξ，即y=Xβ+ξ，A=X,x=β
	        
            %生成用于稀疏信号分组的下标集合，这里按照顺序分组
            for i = 1 : g_num(k)
              G{i} = (i-1)*g_len+1 : i*g_len;
            end
            
            %合并观测向量、测量矩阵
	        y1 = [y' zeros(1,n)]'; %(m+n)×1
	        A1 = [A' lambda1*eye(n)]'; %(m+n)×n
            
            %调用GroupL1_ADMM算法
	        At1 = opts.gamma*A'*A+lambda1^2*eye(n);
            opts.rho1 = max(abs(eig(At1)))+1; %求ρ
	        [b1,obj1,iter1,residual1,time1] = GroupL1LAD(A1,y1,G,opts,x_original);
            avgError1(k) = avgError1(k) + norm(b1 - x_original)/norm(x_original);
            
            %调用LAD_ADMM算法
	        At2 = opts.mu1*A'*A+lambda1^2*eye(n);
            opts.rho2 = max(abs(eig(At2)))+1;
	        [b2,obj2,iter2,residual2,time2] = SGLAD(A1,y1,lambda2,x_original,G,opts);
            avgError2(k) = avgError2(k) + norm(b2 - x_original)/norm(x_original);
        end
    end 
    
    %求多次实验结果的平均值
    avgError1 = avgError1/d;
    avgError2 = avgError2/d;


%%~~~~~~~绘图~~~~~~~%% 
    plot(0:6, avgError1,'-*b', 0:6,avgError2,'-or');
    xlabel('groupNums');
    ylabel('Relative error of recovery');
    set(gca,'xticklabel',{'0','16','32','64','128','256','512'});
    h=legend('$GroupL_{1}LAD$','$SGLAD$');
    set(h,'Interpreter','latex','fontsize',10);
    xlim([0,6]);

