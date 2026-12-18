function [c] = timeoptimalpathspeed(omegai,si,tau,deltav,L2,Na,Mv)
% Assignment 1.1 (4SC000, 2022-2023): time-optimal speed along a path of
% lines and circular arcs, from rest to rest, with |sddot| <= L1,
% omega_i*sdot^2 <= L2 and sdot <= L3, where L1 = Na*deltav/tau and
% L3 = Mv*deltav. The state (s_k, v_k) lives on a grid and the minimum number
% of steps is found by dynamic programming with cost 1 per step.
% Output: c = [c_{1,0} ... c_{1,h-1}; c_{2,0} ... c_{2,h-1}], T = tau*h.

% parameters
dt = tau;
dv = deltav;
ds = dt*dv;
L = [Na*dv/tau L2 Mv*deltav];

nv = Mv;
ns = floor(si(end)/ds);
nx = (ns+1)*(nv+1);
h  = 1000;

% spline coefficients
c = zeros(4,h);

% formulation
M = zeros(nx,nx);
for i = 1:nx
    s_    = floor((i-1)/(nv+1));
    v_    = mod(i-1,nv+1);
    omegai_    = omegai(sum(s_*ds >= [0 si+1e-8]));
    for j = 1:nx
        s_1    = floor((j-1)/(nv+1));
        v_1    = mod(j-1,nv+1);
        c_      = [tau^3/6 -tau^2/2; -tau^2/2 tau]/(-tau^4/12)*[ (v_1-v_)*dv; (s_1-s_-v_)*ds];
        c1     = c_(1);
        c2     = c_(2);
        if c2 < 0 && c1 > 0
            vintmax = v_*dv-c1^2/(2*c2);
        else
            vintmax = v_*dv;
        end
        if abs(c1) > L(1) || abs(c1+tau*c2) > L(1) || omegai_*vintmax^2 > L(2) || vintmax > L(3) 
            M(i,j) = nx+1;
        else
            M(i,j) = s_1*(nv+1)+v_1+1;
        end
    end
    
end
Jh = inf*ones(nx,1); Jh(ns*(nv+1)+1) = 1;

% Get policy with DP and run system
[mu,J,h] = dpopttime( M,Jh);

% obtain u and x for the given initial position from the policy obtain (get
% optimal path)
s       = zeros(1,h+1);
v       = zeros(1,h+1);
xbar    = zeros(1,h+1);
a       = zeros(1,h);
abar    = zeros(1,h);
c       = zeros(2,h);
xbar(1) = 1;
s(1)    = floor((xbar(1)-1)/(nv+1));
v(1)    = mod(xbar(1)-1,nv+1);

for k = 1:h+1
    abar(:,k)     = mu(xbar(:,k));
    xbar(:,k+1)   = M(xbar(:,k),abar(:,k));
    s(:,k+1)      = floor( (xbar(:,k+1)-1)/(nv+1) );
    v(:,k+1)      = mod( (xbar(:,k+1)-1),nv+1 );
    c_            = [tau^3/6 -tau^2/2; -tau^2/2 tau]/(-tau^4/12)*[ (v(:,k+1)-v(:,k))*dv; (s(:,k+1)-s(:,k)-v(:,k))*ds];
    c(:,k)        = c_;
end


end

function [mu,J_2,Topt] = dpopttime( M, Jh)

h         = 1000;
[n,~]     = size(M);
J_        = inf*ones(n+1,h+1); % last state always has inf cost
J_(1:n,end) = Jh; J_(n+1,end) = inf;
mu        = inf*ones(n,1);
for k = h:-1:1
    for i = 1:n
        if J_(i,k+1) == inf
            [J_(i,k),u_] = min( 1+J_(M(i,:)',k+1) );
            if J_(i,k) ~= inf
                mu(i) = u_;
            end
        else
            J_(i,k) = J_(i,k+1);
        end
    end
    if all(J_(:,k)==(J_(:,k+1)))
        Topt = h-k-1;
        break
    end
end
if k == 1
    disp('DP algorithm terminated without finding a solution, increase number of steps')
end
J_2 = J_(1:n,k+1:h+1);
end
