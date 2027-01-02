function [c] = timeoptimalarmspeed(omegai,si,tau,deltav,taubar,Mv,xi0)
% Assignment 1.2 (4SC000, 2022-2023): as timeoptimalpathspeed, but the path
% is followed by the end effector of a two-link planar robot arm and the only
% constraints are the joint torque bounds |tau_1|, |tau_2| <= taubar, checked
% at the sampling times (constraintsviolated.m). xi0 = [x(0) y(0) theta(0)].

% parameters
dt = tau;
dv = deltav;
ds = dt*dv;

nv = Mv;
ns = floor(si(end)/ds); % Ms
nx = (ns+1)*(nv+1);

x0     = xi0(1);
y0     = xi0(2);
theta0 = xi0(3);

% compute theta(s), x(s), y(s) on the grid of s
sL    = si(end);
svec  = 0:ds:sL;
inds  = 1;
p_i_1 = [x0;y0;theta0;0];
x = zeros(size(svec)); y = x; theta = x;
for i = 1:length(svec)
    s = svec(i);
    if s >= si(inds) && i~= length(svec)
        inds = inds+1;
        p_i_1 = [x(i-1);y(i-1);theta(i-1);svec(i-1)];
    end
    if omegai(inds) == 0 % line
        theta(i) = p_i_1(3);
        x(i)     = p_i_1(1) + cos(theta(i))*(s-p_i_1(4));
        y(i)     = p_i_1(2) + sin(theta(i))*(s-p_i_1(4));
    else % circular arc
        theta(i) = p_i_1(3) + omegai(inds)*(s-p_i_1(4));
        x(i)     = p_i_1(1) + 1/omegai(inds)*(sin(theta(i))-sin(p_i_1(3)));
        y(i)     = p_i_1(2) - 1/omegai(inds)*(cos(theta(i))-cos(p_i_1(3)));
    end
end

% formulation: M(i,j) is the successor of state i when choosing grid point j
% (nx+1 is an absorbing state with infinite cost, i.e. a forbidden move)
M = zeros(nx,nx);
for i = 1:nx
    s_    = floor((i-1)/(nv+1));
    v_    = mod(i-1,nv+1);
    omegai_    = omegai(sum(s_*ds >= [0 si+1e-8]));
    for j = 1:nx
        s_1    = floor((j-1)/(nv+1));
        v_1    = mod(j-1,nv+1);
        c_      = [tau^3/6 -tau^2/2; -tau^2/2 tau]/(-tau^4/12)*[ (v_1-v_)*dv; (s_1-s_-v_)*ds];
        s       = s_*ds;
        sdot    = v_*dv;
        sddot   = c_(1);
        if constraintsviolated(s,sdot,sddot,x(s_+1),y(s_+1),theta(s_+1),omegai_,taubar) == 1
            M(i,j) = nx+1;
        else
            M(i,j) = s_1*(nv+1)+v_1+1;
        end
    end
end
Jh = inf*ones(nx,1); Jh(ns*(nv+1)+1) = 1;

% Get policy with DP and run system
[mu,J] = dpopttime( M,Jh);
h = J(1)-1;
% optimal grid points from (0,0) and the corresponding coefficients
s      = zeros(1,h+1);
v      = zeros(1,h+1);
xbar   = zeros(1,h+1);
abar   = zeros(1,h);
c      = zeros(2,h);
xbar(1)   = 1;
for k = 1:h
    abar(:,k)     = mu(xbar(:,k));
    xbar(:,k+1)   = M(xbar(:,k),abar(:,k));
    s(:,k+1)      = floor( (xbar(:,k+1)-1)/(nv+1) );
    v(:,k+1)      = mod( (xbar(:,k+1)-1),nv+1 );
    c_            = [tau^3/6 -tau^2/2; -tau^2/2 tau]/(-tau^4/12)*[ (v(:,k+1)-v(:,k))*dv; (s(:,k+1)-s(:,k)-v(:,k))*ds];
    c(:,k)        = c_;
end

end

function [mu,J_2,Topt] = dpopttime( M, Jh)
% Minimum number of steps to the terminal state (cost 1 per step), by
% value iteration until the cost-to-go no longer changes.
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
