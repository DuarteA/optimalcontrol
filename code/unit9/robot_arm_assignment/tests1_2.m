% Test script for Assignment 1.2: runs timeoptimalarmspeed for one torque
% bound (opt1), checks the torque constraint (3) at the sampling times and
% plots the acceleration, position and speed. Building the transition table
% calls constraintsviolated for every pair of grid points, so a run takes a
% few minutes.
clear all, close all,

omegai = [0 50 0];
tau    = 0.2;
Mv     = 30;
deltav = 0.05;
si     = [0.3 0.4 floor(0.645/(deltav*tau))*deltav*tau];

x0     = 0.5;
y0     = 0.5;
theta0 = pi/2*0.9;
xi0    = [x0 y0 theta0]';

opt1   = 3;   % test case 1..6
taubars = [2 1 0.5 0.2 0.1 0.05];
taubar  = taubars(opt1);

% path x(s), y(s), theta(s) on the grid of s (for the check below)
sL    = si(end);
svec  = 0:tau*deltav:sL;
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

c = timeoptimalarmspeed(omegai,si,tau,deltav,taubar,Mv,xi0);

dt = tau;
ds = dt*deltav;
h    = size(c,2)-1;
v    = zeros(1,h+2);
s    = zeros(1,h+2);
a    = zeros(2,h+2);
a(1:2,1) = c(1,1);

constraintviolation = 0;
for k = 1:h+1
    a(1,k+1) = c(1,k)+dt*c(2,k);
    a(2,k)   = c(1,k);
    v(k+1)   = v(k)+c(1,k)*dt+c(2,k)*dt^2/2;
    s(k+1)   = s(k)+dt*v(k)+c(1,k)*dt^2/2+c(2,k)*dt^3/6;
    s_       = round(s(k)/ds);
    omegai_  = omegai(sum(s(k) >= [0 si+1e-8]));
    if constraintsviolated(s(k),v(k),c(1,k),x(s_+1),y(s_+1),theta(s_+1),omegai_,taubar) == 1
        constraintviolation = 1;
    end
end
fprintf('taubar = %g: h = %d steps, T = %.2f s, constraint violation = %d\n', taubar, h+1, (h+1)*tau, constraintviolation);

% Plots
figure(1)
kvec = 0:h+1;
subplot(1,3,1)
for k = 1:h+1
    plot([k-1 k],[a(2,k) a(1,k+1)])
    hold on
end
xlabel('time step'), legend({'a_k'}), set(gca,'FontSize',18), grid on
subplot(1,3,2)
stem(kvec,s)
xlabel('time step'), legend({'s_k'}), set(gca,'FontSize',18), grid on
subplot(1,3,3)
stem(kvec,v)
xlabel('time step'), legend({'v_k'}), set(gca,'FontSize',18), grid on
set(1,'Position',[9 507 1426 293])
