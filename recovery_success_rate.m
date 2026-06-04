%%求算法的恢复成功率

clear all
close all
clc

%%~~~~~~~公共参数~~~~~~~%%
  m = 500;
  n = 1000;
  s = 50;
  opt_x = 'randn';
  opt_matrix = 'randn';
  lambda1 = 0.01;
  lambda2 = 0.9;
  g_num = 100; %分组数，g_num就是论文中的d
  g_len = round(n/g_num); %每组里面元素的数量，g_len就是论文中的k0
  sigma = 0.01;
  
  opts.tol = 1e-4; 
  opts.max_iter = 200;
  opts.gamma = 1.2;
  opts.mu1 = 1.2;
  opts.eta = sigma*(sqrt(g_len)+sqrt(2*(log(g_num*m)))); %求η
  opts.g_num = g_num;
  
  
%%~~~~~~~主程序~~~~~~~%%
      
    %多次随机实验比较时间和精度
    d = 100;
    err1 = 0;
    err2 = 0;
    
    for j = 1 : d
       %生成所需要的测量矩阵Phi，s稀疏的信号x
	   [Phi,x] = Phi2_x(m, n, s, g_len, opt_x, opt_matrix);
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
	   opts.rho1 = max(abs(eig(At1)))+1 %求ρ
	   [b1,obj1,iter1,residual1,time1] = GroupL1LAD(A1,y1,G,opts,x_original);
       err1 = err1 + norm(b1 - x_original)/norm(x_original);
       
       %调用LAD_ADMM算法
	   At2 = opts.mu1*A'*A+lambda1^2*eye(n);
	   opts.rho2 = max(abs(eig(At2)))+1 %求ρ
	   [b2,obj2,iter2,residual2,time2] = SGLAD(A1,y1,lambda2,x_original,G,opts);
       err2 = err2 + norm(b2 - x_original)/norm(x_original);    
    end

    %求多次实验结果的平均值
    err1 = err1/d;
    err2 = err2/d;

    %block l_1 bound
%     b1normGi = 0;
%     b2normGi = 0;
%     for i = 1 : g_num
%         normGi1 = norm(b1(G{i}));
%         normGi2 = norm(b2(G{i}));
%         if normGi1 > 0
%            b1normGi = b1normGi + norm(b1(G{i}) - x_original(G{i}));
%         end
%         if normGi2 > 0
%            b2normGi = b2normGi + norm(b2(G{i}) - x_original(G{i}));
%         end
%     end 


%%~~~~~~~绘图~~~~~~~%%
    xxx = [1:n];
    figure(1)
    scatter(xxx,x_original,55,'r','o');
    hold on;
    scatter(xxx,b1,55,'b','s');
    set(gca,'xlim',[0 n]);
    t = title('$GroupL_{1}LAD$');
    xlabel('ith component');
    ylabel('value');
    legend('true beta','beta');
    set(t,'Interpreter','latex','fontsize',12);
    figure(2)
    scatter(xxx,x_original,55,'r','o');
    hold on;
    scatter(xxx,b2,55,'b','s');
    set(gca,'xlim',[0 n]);
    t = title('$SGLAD$');
    xlabel('ith component');
    ylabel('value');
    legend('$SGLAD$');
    legend('true beta','beta');
    set(t,'Interpreter','latex','fontsize',12);
    

