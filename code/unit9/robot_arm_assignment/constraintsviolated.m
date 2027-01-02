function out = constraintsviolated(s,sdot,sddot,x,y,theta,wi,taubar)
% Returns 1 if the joint torques needed to move the end effector at (x,y),
% heading theta, curvature wi, with path speed sdot and acceleration sddot,
% exceed taubar in absolute value (constraint (3) of the assignment), else 0.

L1 = 0.7;  L2 = 0.7;
r1 = 0.35; r2 = 0.35;
m1 = 0.2;  m2 = 0.2;
I1 = 0.033; I2 = 0.033;

% xdot, ydot, xddot, yddot (path x(s), y(s) with x' = cos(theta), y' = sin(theta), theta' = wi)
xdot  = cos(theta)*sdot;
ydot  = sin(theta)*sdot;
xddot = -sin(theta)*sdot^2*wi+cos(theta)*sddot;
yddot = cos(theta)*sdot^2*wi+sin(theta)*sddot;

% f, g, h and their time derivatives
f = (x^2+y^2-(L1^2+L2^2))/(2*L1*L2);
g = y/x;
h = L2/sqrt(x^2+y^2);

fdot  = (x*xdot+y*ydot)/(L1*L2);
fddot =  (xdot^2+ydot^2+x*xddot+y*yddot)/(L1*L2);

gdot  = ydot/x-y*xdot/x^2;
gddot = yddot/x-2*ydot*xdot/x^2+2*y*xdot^2/x^3-y*xddot/x^2;

hdot  = -L2*(x*xdot+y*ydot)/(sqrt(x^2+y^2)^3);
hddot = 3*L2*(x*xdot+y*ydot)^2/(sqrt(x^2+y^2)^5)-L2*(xdot^2+ydot^2+x*xddot+y*yddot)/(sqrt(x^2+y^2)^3);

% joint angles and their derivatives (inverse kinematics)
theta2 = acos(f);

theta2dot = -fdot/sqrt(1-f^2);
theta1dot = gdot/(1+g^2)-(hdot*sin(theta2)+h*cos(theta2)*theta2dot)/sqrt(1-(h*sin(theta2))^2);

theta2ddot = -f*fdot^2/(sqrt(1-f^2)^3)-fddot/sqrt(1-f^2);
theta1ddot = gddot/(1+g^2)-2*g*gdot^2/(1+g^2)^2-h*sin(theta2)*(hdot*sin(theta2)+h*cos(theta2)*theta2dot)^2/sqrt(1-(h*sin(theta2))^2)^3-(hddot*sin(theta2)+2*hdot*cos(theta2)*theta2dot-h*sin(theta2)*theta2dot^2+h*cos(theta2)*theta2ddot)/sqrt(1-(h*sin(theta2))^2);

% torques from the dynamics model
m11  = m1*r1^2+I1+m2*(L1^2+r2^2+2*L1*r2*cos(theta2))+I2;
m12  = m2*(L1*r2*cos(theta2)+r2^2)+I1;
m21  = m12;
m22  = m2*r2^2+I2;

c121 = -m2*L1*r2*sin(theta2);
c211 = c121;
c221 = c121;
c112 = -c121;

tau = [m11 m12;m21 m22]*[theta1ddot;theta2ddot]+[c121*theta2dot c211*theta1dot+c221*theta2dot;c112*theta1dot 0]*[theta1dot;theta2dot];

if abs(tau(1))>taubar || abs(tau(2))>taubar
    out = 1;
else
    out = 0;
end

end
