% Test script for Assignment 1.1: runs timeoptimalpathspeed on one of six
% test cases (opt1), checks constraints (2) along the result and plots the
% acceleration, position and speed at the sampling times.
clear all, close all,

omegai = [0 50 0];
tau    = 0.2;
Mv     = 30;
L2     = 10;
Na     = 5;
deltav = 0.05;
si     = [0.3 0.4 floor(0.645/(deltav*tau))*deltav*tau];

opt1   = 1;   % test case 1..6
switch opt1
    case 1
        % nominal
    case 2
        omegai = [0 25 0];
    case 3
        si     = [0.1 0.4 floor(0.645/(deltav*tau))*deltav*tau];
    case 4
        Mv     = 10;
    case 5
        Na     = 3;
    case 6
        tau    = 0.1;
        L2     = 2;
end

L = [Na*deltav/tau L2 Mv*deltav];

c = timeoptimalpathspeed(omegai,si,tau,deltav,L2,Na,Mv);

dt = tau;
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
    omegai_  = omegai(sum(s(k) >= [0 si+1e-8]));
    if c(2,k) < 0 && c(1,k) > 0
        vintmax = v(k)-c(1,k)^2/(2*c(2,k));
    else
        vintmax = v(k);
    end
    if a(1,k+1) > L(1)+1e-8 || a(2,k) > L(1)+1e-8 || omegai_*vintmax^2 > L(2)+1e-8 || vintmax > L(3)+1e-8
        constraintviolation = 1;
    end
end
fprintf('h = %d steps, T = %.2f s, constraint violation = %d\n', h+1, (h+1)*tau, constraintviolation);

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
