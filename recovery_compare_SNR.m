%%不同稀疏度下算法信噪比

clear all
close all
clc

%%~~~~~~~公共参数~~~~~~~%%
  m = 256;
  n = 1024;
  s = [8,16,32,48,64,80,96,112,128,160,192,224,256]; %稀疏度向量
  opt_x = 'randn';
  opt_matrix = 'randn';
  lambda1 = 0.01;
  lambda2 = 0.9;
  g_num = 128; %分组数，g_num就是论文中的d
  g_len = round(n/g_num); %每组里面元素的数量，g_len就是论文中的k0
  sigma = 0.01;
  
  opts.tol = 1e-4; 
  opts.max_iter = 200;
  opts.gamma = 1.2;
  opts.mu1 = 1.2;
  opts.eta = sigma*(sqrt(g_len)+sqrt(2*(log(g_num*m)))); %求η
  opts.g_num = g_num;
  
   
%%~~~~~~~主程序~~~~~~~%%
    
    %多次随机实验比较信噪比
    d = 100; %随机试验次数
    avgSNR1 = zeros(length(s),1); %用于保存不同稀疏度的信噪比
    avgSNR2 = zeros(length(s),1);
    

    for k = 1 : length(s)
        si = s(k); 
        for j = 1 : d
            %生成所需要的测量矩阵Phi，s稀疏的信号x
	        [Phi,x] = Phi1_x(m, n, si, g_len, opt_x, opt_matrix);
            x_original = x;
	        A = Phi;
            y = A*x+normrnd(0, 0.01, m, 1); %生成观测向量。y=Ax+ξ，即y=Xβ+ξ，A=X,x=β
	        
            %生成用于稀疏信号分组的下标集合，这里按照顺序分组
            for i = 1 : g_num
              G{i} = (i-1)*g_len+1 : i*g_len;
            end
            
            %合并观测向量、测量矩阵
	        y1 = [y' zeros(1,n)]'; %(m+n)×1
	        A1 = [A' lambda1*eye(n)]'; %(m+n)×n
            
            %调用GroupL1_ADMM算法
	        At1 = opts.gamma*A'*A+lambda1^2*eye(n);
            opts.rho1 = max(abs(eig(At1)))+1; %求ρ
	        [b1,obj1,iter1,residual1,time1] = GroupL1LAD(A1,y1,G,opts,x_original);
            avgSNR1(k) = avgSNR1(k) + 20*log10(norm(x_original)/norm(b1 - x_original));
            
            %调用LAD_ADMM算法
	        At2 = opts.mu1*A'*A+lambda1^2*eye(n);
            opts.rho2 = max(abs(eig(At2)))+1;
	        [b2,obj2,iter2,residual2,time2] = SGLAD(A1,y1,lambda2,x_original,G,opts);
            avgSNR2(k) = avgSNR2(k) + 20*log10(norm(x_original)/norm(b2 - x_original));
        end
    end 
    
    %求多次实验结果的平均值
    avgSNR1 = avgSNR1/d;
    avgSNR2 = avgSNR2/d;


%%~~~~~~~绘图~~~~~~~%%    
    figure
    plot(0:12,avgSNR1,'-*b', 0:12,avgSNR2,'-or');
    xlabel('s');
    ylabel('SNR');
    set(gca,'XTick',[0:1:12]);
    set(gca,'XTicklabel',{'8','16','32','48','64','80','96','112','128','160','192','224','256'});
    h=legend('$GroupL_{1}LAD$','$SGLAD$');
    set(h,'Interpreter','latex','fontsize',10);
    
