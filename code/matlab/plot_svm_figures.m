function plot_svm_figures(root)
% Actual SVM fits on independent synthetic training and test samples.
if nargin == 0
    root = fullfile(fileparts(mfilename('fullpath')), '..', '..');
end
out = fullfile(root,'figures','svm');
if ~isfolder(out), mkdir(out); end
rng(20261130,'twister');
[Xtr,Ytr] = makeRings(60);
[Xte,Yte] = makeRings(100);
order = [-1;1];
names = ["Linear";"Gaussian (RBF)"];
displayNames = ["线性核";"高斯核"];
blue = [.298 .471 .659]; red = [.835 .385 .285];
gridX = linspace(-2.7,2.7,181);
[GX,GY] = meshgrid(gridX,gridX);
G = [GX(:),GY(:)];
accuracy = zeros(2,1); balancedAccuracy = accuracy; nSV = accuracy;
counts = zeros(2,4);
fig = figure('Visible','off','Color','w','Units','centimeters', ...
    'Position',[1 1 18 15]);
set(fig,'DefaultAxesFontName',ml_chinese_font(),'DefaultTextFontName',ml_chinese_font());
cleanup = onCleanup(@() close(fig));
tl = tiledlayout(fig,2,2,'TileSpacing','compact','Padding','compact');
for k = 1:2
    if k == 1
        mdl = fitcsvm(Xtr,Ytr,'KernelFunction','linear', ...
            'BoxConstraint',1,'Standardize',true,'ClassNames',order);
    else
        mdl = fitcsvm(Xtr,Ytr,'KernelFunction','gaussian', ...
            'KernelScale',0.8,'BoxConstraint',1,'Standardize',true,'ClassNames',order);
    end
    [pg,score] = predict(mdl,G);
    z = reshape(score(:,mdl.ClassNames==1),size(GX));
    pred = predict(mdl,Xte);
    M = confusionmat(Yte,pred,'Order',order);
    assert(isequal(sum(M,2),[100;100]));
    accuracy(k) = sum(diag(M))/sum(M(:));
    balancedAccuracy(k) = mean(diag(M)./sum(M,2));
    counts(k,:) = [M(1,1),M(1,2),M(2,1),M(2,2)];
    nSV(k) = nnz(mdl.IsSupportVector);
    ax = nexttile(tl,k);
    contourf(ax,GX,GY,reshape((pg+1)/2,size(GX)),[-.5 .5 1.5],'LineStyle','none');
    colormap(ax,[.86 .92 .97;.99 .88 .84]); clim(ax,[0 1]);
    hold(ax,'on');
    if min(z(:))<0 && max(z(:))>0
        contour(ax,GX,GY,z,[0 0],'k','LineWidth',1.4);
    end
    h1 = scatter(ax,Xtr(Ytr==-1,1),Xtr(Ytr==-1,2),16,blue,'filled','Marker','o');
    h2 = scatter(ax,Xtr(Ytr==1,1),Xtr(Ytr==1,2),16,red,'filled','Marker','s');
    sv = mdl.IsSupportVector;
    h3 = scatter(ax,Xtr(sv,1),Xtr(sv,2),42,'k','Marker','o','LineWidth',.65);
    axis(ax,'equal'); xlim(ax,[-2.7 2.7]); ylim(ax,[-2.7 2.7]);
    xlabel(ax,'x_1'); ylabel(ax,'x_2');
    title(ax,sprintf('(%c) %s：训练集','a'+k-1,char(displayNames(k))));
    legend(ax,[h1 h2 h3],{'负类','正类','支持向量'}, ...
        'Location','southoutside','Orientation','horizontal','FontSize',6.5,'Box','off');
    styleAxis(ax);
    ax2 = nexttile(tl,k+2);
    imagesc(ax2,M,[0 100]);
    colormap(ax2,[linspace(.95,.18,101)' linspace(.97,.36,101)' linspace(1,.57,101)']);
    axis(ax2,'square');
    set(ax2,'YDir','reverse','XTick',1:2,'YTick',1:2, ...
        'XTickLabel',{'-1','+1'},'YTickLabel',{'-1','+1'});
    for i=1:2
        for j=1:2
            tc=[0 0 0]; if M(i,j)>55, tc=[1 1 1]; end
            text(ax2,j,i,sprintf('%d',M(i,j)),'HorizontalAlignment','center', ...
                'FontWeight','bold','FontSize',11,'Color',tc);
        end
    end
    xlabel(ax2,'预测类别'); ylabel(ax2,'真实类别');
    title(ax2,sprintf('(%c) 测试准确率 = %.1f%%','c'+k-1,100*accuracy(k)));
    styleAxis(ax2);
end
T = table(names,nSV,accuracy,balancedAccuracy,counts(:,1),counts(:,2), ...
    counts(:,3),counts(:,4),'VariableNames',{'Kernel','SupportVectors', ...
    'Accuracy','BalancedAccuracy','TrueNeg','FalsePos','FalseNeg','TruePos'});
disp(T);
writetable(T,fullfile(out,'matlab_svm_metrics.csv'));
set(findall(fig,'-property','FontName'),'FontName',ml_chinese_font());
exportgraphics(fig,fullfile(out,'matlab_svm_diagnostics.pdf'),'ContentType','vector');
savefig(fig,fullfile(out,'matlab_svm_diagnostics.fig'));
fid=fopen(fullfile(out,'matlab_version.txt'),'w');
assert(fid>=0,'Unable to record MATLAB version.');
fprintf(fid,'%s\n',version); fclose(fid);
end

function [X,Y]=makeRings(n)
Y=[-ones(n,1);ones(n,1)];
theta=2*pi*rand(2*n,1);
r=[.75+.10*randn(n,1);1.65+.10*randn(n,1)];
X=[r.*cos(theta),r.*sin(theta)]+.16*randn(2*n,2);
end

function styleAxis(ax)
set(ax,'FontName',ml_chinese_font(),'FontSize',8,'LineWidth',.7, ...
    'TickDir','out','Box','on','Layer','top');
end
