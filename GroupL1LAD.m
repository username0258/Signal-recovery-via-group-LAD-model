function [b,obj,iter,residual,time] = GroupL1_ADMM(A1,y1,G,opts,x_original)

% Solve the group l1-minimization problem by ADMM
%
% min \sum_{g \in G} ||b_g||_2, s.t. y1-A1*b=x
%
% ---------------------------------------------
% Input:
%       A1      -    r*c matrix
%       y1      -    r*1 matrix
%       G       -    a cell indicates a partition of 1:c
%       opts    -    Structure value in Matlab. The fields are
%           opts.tol        -   termination tolerance
%           opts.max_iter   -   maximum number of iterations
%           opts.gamma      -   stepsize for dual variable updating in ADMM
%           opts.rho1           
%           opts.eta
%
% Output:
%       b         -    c*1 matrix
%       obj       -    objective function value
%       iter      -    number of iterations
%       relerr    -    relative error of b_old and b                         
%       residual  -    norm(Ax-b)/norm(b) 残差          


%%~~~~~~~公共参数~~~~~~~%%
tol = 1e-3; 
max_iter = 100;
gamma = 1e-2;
rho1 = 1; 
eta = 1;
g_num = 1;

if ~exist('opts', 'var')
    opts = [];
end    
if isfield(opts, 'tol');         tol = opts.tol;              end
if isfield(opts, 'max_iter');    max_iter = opts.max_iter;    end
if isfield(opts, 'rho1');        rho1 = opts.rho1;            end
if isfield(opts, 'gamma');       gamma = opts.gamma;          end
if isfield(opts, 'eta');         eta = opts.eta;              end
if isfield(opts, 'g_num');       g_num = opts.g_num;          end


[r,c] = size(A1); %求r和c, r=m+n, c=n

b = zeros(c,1);
x = zeros(r,1);
z = zeros(r,1);

start_time  = tic;

%%~~~~~~~算法主体~~~~~~~%%
for iter = 1 : max_iter
    
	% update b
	b_old = b;

    tb = b - A1'*((A1*b-y1-x-z/gamma)/rho1);
	k = zeros(size(b));
    for i = 1 : g_num
        tn = norm(x_original(G{i}));
        tbi = tb(G{i});
        if tn > 0
           k(G{i}) = shrink22(tbi,1/(gamma*rho1));
        else
           k(G{i}) = zeros(size(tbi));
        end
    end
    b = k;
   

	% update x
    xt = norm(A1*b-y1,1);
    if xt < eta
        x = A1*b-y1-z/gamma;
    else
         x = min(max(A1*b-y1,-eta/r),eta/r)-z/gamma;
    end
    

	% update z
	z = z - gamma*(A1*b - y1 - x);

	% stop conditions & outputs
	relerr = norm(b - b_old)/max(norm(b), 1);
    residual = norm(A1*b - y1)/norm(y1);
	obj = compute_obj(b,g_num,G);
    
    if relerr < tol && iter > 200
        break;
    end 
end
   time = toc(start_time);
end


function obj = compute_obj(b,g_num,G)
  obj = 0;
  for j = 1 : g_num
      obj = obj + norm(b(G{j}));
  end
end

function bi = shrink22(r,mu)
   bi = r/norm(r)*max(0,norm(r)-mu);
end
