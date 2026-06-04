function [Phi, x] = Phi1_x(m, n, s, g_len, Opt_x, Opt_Phi)
% 根据要求产生所需要的测量矩阵Phi，s稀疏的信号x。
%           m: 测量矩阵的行数
%           n: 测量矩阵的列数
%           s: 稀疏度
%       Opt_x: 表示待恢复信号x的数据类型('randn','rand','1'三种类型)
%     Opt_Phi: 表示测量矩阵的数据类型('randn','rand','hada-mard'三种类型)

  %%生成s稀疏度的原始信号x
  p = randperm(n);
  x = zeros(n,1);
  for i  = 1 : s/g_len
    b = g_len*i*3;
    x(b+1:b+g_len) = randn(g_len,1);
  end
  if(s < g_len)
    x(11:10+s) = randn(s,1);
  end
  %x(p(1:s)) = randn(s,1);
  
  %%生成所需的测量矩阵
  switch Opt_Phi
      case  'randn'
             Phi = normrnd(0,1,m,n); %生成m×n形式的正态分布的随机数矩阵，0代表均值，1代表标准差
      case  'rand'
             Phi = rand(m,n);
      case   'hada-mard'
             Phi_original = hadamard(n); 
             Index = randperm(n,m);
             Phi = Phi_original(Index,:)/sqrt(n);
      case   'Gauss'
             Phi = normrnd(0,1/sqrt(m),m,n);
      otherwise
          disp('请仔细检查参数，确保您的输入合乎规范。')
  end
  
end