function [b,obj,iter,residual,time] = LAD_ADMM(A1,y1,lambda2,x_original,G,opts)

% Solve the group LAD by ADMM
%
% min \lambda2||b||_2,1+||r1||_1, s.t. y1-A1*b=r1
%
% ---------------------------------------------
% Input:
%       A1      -    r*c matrix
%       y1      -    r*1 matrix
%       G       -    a cell indicates a partition of 1:c
%       opts    -    Structure value in Matlab. The fields are
%           opts.tol        -   termination tolerance
%           opts.max_iter   -   maximum number of iterations
%           opts.mu         -   stepsize for dual variable updating in ADMM
%           opts.rho2       -   rho2>=1, ratio used to increase mu
%
% Output:
%       b         -    c*1 matrix
%       obj       -    objective function value
%       err       -    residual of b
%       iter      -    number of iterations
%       relerr    -    relative error of b_old and b                         
%       residual  -    norm(Ax-b)/norm(b) 残差          


%%~~~~~~~公共参数~~~~~~~%%
tol = 1e-3; 
max_iter = 100;
mu1 = 1e-4;
rho2 = 1; 
g_num = 1;

if ~exist('opts', 'var')
    opts = [];
end    
if isfield(opts, 'tol');         tol = opts.tol;              end
if isfield(opts, 'max_iter');    max_iter = opts.max_iter;    end
if isfield(opts, 'rho2');        rho2 = opts.rho2;            end
if isfield(opts, 'mu1');         mu1 = opts.mu1;              end
if isfield(opts, 'g_num');       g_num = opts.g_num;          end


[r,c] = size(A1); %求r和c
b = zeros(c,1);
r1 = zeros(r,1);
a1 = zeros(r,1);

start_time  = tic;

%%~~~~~~~算法主体~~~~~~~%%
for iter = 1 : max_iter
    
	% update b
	b_old = b;
    tb = b - A1'*((A1*b-y1-r1-a1/mu1)/rho2);
    k = zeros(size(b));
    for i = 1 : g_num
		tn = norm(x_original(G{i}));
        tbi = tb(G{i});
        if tn > 0
           k(G{i}) = shrink22(tbi,lambda2/(mu1*rho2));
        else
           k(G{i}) = zeros(size(tbi));
           
        end 
    end
	b = k;


	% update r1
	tr1 = A1*b-y1-a1/mu1;
    r1 = shrink12(tr1,1/mu1);
    
	% update a1
	a1 = a1 - mu1*(A1*b - y1 - r1);
	
	% stop conditions & outputs
	relerr      = norm(b - b_old)/max(norm(b), 1);
    residual    = norm(A1*b - y1)/norm(y1);
	obj = compute_obj(b,G);
    
    if relerr < tol && iter > 50
        break;
    end 
end
   time = toc(start_time);
end

function obj = compute_obj(b,G)
   obj = 0;
   for j = 1 : length(G)
       obj = obj + norm(b(G{j}));
   end
end

function b1i = shrink22(r,mu)
    b1i = r/norm(r)*max(0,norm(r)-mu);    
end

function r1i = shrink12(r,mu)
    r1i = sign(r).*max(0,abs(r)-mu);
end