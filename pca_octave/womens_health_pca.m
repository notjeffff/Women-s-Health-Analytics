clc;
clear;
close all;

disp('PCA FILE RUNNING');

% Load dataset
data = csvread('octave_pca_data.csv');

% Use all columns as features
X = data;

% Standardize the data
X_mean = mean(X);
X_std = std(X);

% Avoid divide by zero
X_std(X_std == 0) = 1;

X_norm = (X - X_mean) ./ X_std;

% Covariance matrix
C = cov(X_norm);

% Eigen decomposition
[V,D] = eig(C);

% Sort eigenvalues in descending order
[eigenvalues, idx] = sort(diag(D),'descend');

V = V(:,idx);

% Select first 2 principal components
V_k = V(:,1:2);

% Project data
Z = X_norm * V_k;

% PCA Scatter Plot
figure;
scatter(Z(:,1), Z(:,2), 20, 'filled');

xlabel('Principal Component 1');
ylabel('Principal Component 2');
title('PCA Projection of Women Health Dataset');

grid on;

pause(2);

% Scree Plot
figure;
plot(eigenvalues,'-o','LineWidth',2);

xlabel('Principal Component');
ylabel('Eigenvalue');
title('Scree Plot');

grid on;

disp('First 5 projected rows:');
disp(Z(1:5,:));