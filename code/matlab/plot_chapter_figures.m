function plot_chapter_figures(rootDir)
% Reproducible vector illustrations of the existing chapter concepts.
% All observations are constructed teaching examples, not empirical data.
out = fullfile(rootDir,'figures','chapters');
if ~exist(out,'dir'), mkdir(out); end
blue = [0.24 0.40 0.55]; teal = [0.18 0.49 0.46];
rust = [0.70 0.31 0.22]; gray = [0.47 0.51 0.55];

% 1. Exact constructed samples from the foundations chapter.
[f,a] = canvas();
scatter(a,1:4,60:10:90,54,blue,'filled');
xlabel(a,'特征 x（小时）'); ylabel(a,'响应 y（分）');
xlim(a,[0.5 4.5]); ylim(a,[55 95]); xticks(a,1:4);
finish(f,out,'01_samples');

% 2. Constructed non-collinear observations, ordinary least squares.
[f,a] = canvas();
x = (1:7)'; y = [2.0 3.4 3.1 5.8 5.1 7.4 7.0]';
X = [ones(size(x)) x]; b = X\y; yh = X*b;
h1 = plot(a,x,yh,'-','Color',blue,'LineWidth',1.8);
for k=1:numel(x)
    plot(a,[x(k) x(k)],[yh(k) y(k)],'--','Color',rust,'LineWidth',1.1,'HandleVisibility','off');
end
h2 = scatter(a,x,y,40,teal,'filled');
xlabel(a,'特征 x'); ylabel(a,'响应 y');
legend(a,[h1 h2],{'最小二乘拟合','观测样本'},'Location','northwest');
finish(f,out,'02_residuals');

% 3. Exact iteration recurrence for f(x)=(x-3)^2, x0=1.
[f,a] = canvas(); k=0:12;
eta = [0.05 0.2 1.05]; cols = [gray;teal;rust]; sty = {'--','-',':'};
for i=1:numel(eta)
    e = 2*abs(1-2*eta(i)).^k;
    semilogy(a,k,e,sty{i},'Color',cols(i,:),'LineWidth',1.8,...
        'DisplayName',sprintf('学习率 = %.2f',eta(i)));
end
set(a,'YScale','log');
xlabel(a,'迭代次数 k'); ylabel(a,'绝对误差 |x_k - 3|');
legend(a,'Location','best'); finish(f,out,'03_convergence');

% 4. Binary cross-entropy for y=0 and y=1.
[f,a] = canvas(); p=linspace(0.005,0.995,400);
plot(a,p,-log(1-p),'--','Color',blue,'LineWidth',1.8,'DisplayName','真实标签 y = 0');
plot(a,p,-log(p),'-','Color',rust,'LineWidth',1.8,'DisplayName','真实标签 y = 1');
xlabel(a,'预测概率 p'); ylabel(a,'交叉熵损失');
legend(a,'Location','north'); xlim(a,[0 1]); finish(f,out,'04_cross_entropy');

% 5. Exactly five folds; no independent test samples in the grid.
[f,a] = canvas(); M=eye(5);
imagesc(a,M,[0 1]); colormap(a,[0.81 0.87 0.92; teal]);
set(a,'YDir','reverse','XTick',1:5,'YTick',1:5,'XLim',[0.5 5.5],'YLim',[0.5 5.5]);
for i=1:5
    for j=1:5
        if i==j, word='验证集'; c=[1 1 1]; else, word='训练集'; c=[0.15 0.24 0.31]; end
        text(a,j,i,word,'HorizontalAlignment','center','Color',c,'FontSize',11,'FontName',ml_chinese_font());
    end
end
grid(a,'off'); xlabel(a,'折号'); ylabel(a,'验证轮次');
finish(f,out,'05_cross_validation');

% 6. Unit L1 and L2 norm boundaries (not fitted coefficient estimates).
[f,a] = canvas(); t=linspace(0,2*pi,401);
plot(a,cos(t),sin(t),'-','Color',blue,'LineWidth',1.8,'DisplayName','L2 单位范数边界');
plot(a,[1 0 -1 0 1],[0 1 0 -1 0],'--','Color',rust,'LineWidth',1.8,'DisplayName','L1 单位范数边界');
axis(a,'equal'); xlim(a,[-1.25 1.25]); ylim(a,[-1.25 1.25]);
xlabel(a,'系数 w_1'); ylabel(a,'系数 w_2');
legend(a,'Location','southoutside','Orientation','horizontal');
finish(f,out,'06_penalties');

% 7. Binary impurity, entropy in bits with 0 log 0 defined as zero.
[f,a] = canvas(); p=linspace(0,1,401); H=zeros(size(p));
q=p(2:end-1); H(2:end-1)=-q.*log2(q)-(1-q).*log2(1-q);
plot(a,p,H,'-','Color',blue,'LineWidth',1.8,'DisplayName','信息熵（比特）');
plot(a,p,2*p.*(1-p),'--','Color',teal,'LineWidth',1.8,'DisplayName','基尼指数');
xlabel(a,'正类比例 p'); ylabel(a,'节点不纯度');
legend(a,'Location','best'); xlim(a,[0 1]); finish(f,out,'07_impurity');

% 8. Relative ensemble variance under common variance/correlation.
[f,a] = canvas(); B=1:100; rho=[0 0.25 0.75]; cols=[teal;blue;rust]; sty={'-','--',':'};
for i=1:numel(rho)
    plot(a,B,rho(i)+(1-rho(i))./B,sty{i},'Color',cols(i,:),'LineWidth',1.8,...
        'DisplayName',sprintf('相关系数 = %.2f',rho(i)));
end
xlabel(a,'学习器数量 B'); ylabel(a,'相对方差');
legend(a,'Location','best'); ylim(a,[0 1.05]); finish(f,out,'08_ensemble_variance');

% 9. One AdaBoost update using the exact chapter equations.
[f,a] = canvas(); w=ones(5,1)/5; margin=[1;1;1;1;-1];
err=sum(w(margin<0)); alpha=0.5*log((1-err)/err);
next=w.*exp(-alpha*margin); next=next/sum(next);
assert(abs(sum(next)-1)<1e-12 && abs(next(5)-0.5)<1e-12);
h=bar(a,1:5,[w next],'grouped'); h(1).FaceColor=blue; h(2).FaceColor=rust;
xticks(a,1:5); xticklabels(a,{'1','2','3','4','5（错分）'});
xlabel(a,'样本编号'); ylabel(a,'归一化权重'); ylim(a,[0 0.6]);
legend(a,{'更新前','更新后'},'Location','northwest');
finish(f,out,'09_reweight');

% Additional illustrations: exact formulas or explicitly constructed examples.
% 1b. Squared loss versus signed error.
[f,a]=canvas(); e=linspace(-3,3,300);
plot(a,e,e.^2,'Color',blue,'LineWidth',1.8);
xlabel(a,'预测误差 e'); ylabel(a,'平方损失'); xline(a,0,':','Color',gray);
finish(f,out,'01_loss');

% 2b. Same constructed OLS observations as 02_residuals.
[f,a]=canvas(); x=(1:7)'; y=[2.0 3.4 3.1 5.8 5.1 7.4 7.0]';
coef=[ones(size(x)) x]\y;
[W,B]=meshgrid(linspace(coef(2)-.85,coef(2)+.85,130),linspace(coef(1)-3,coef(1)+3,130));
J=zeros(size(W));
for i=1:numel(x), J=J+(W*x(i)+B-y(i)).^2/(2*numel(x)); end
contour(a,W,B,J,12,'LineWidth',1.0); colormap(a,parula(64));
h=plot(a,coef(2),coef(1),'p','MarkerFaceColor',rust,'MarkerEdgeColor',rust,'MarkerSize',12,'LineStyle','none');
xlabel(a,'斜率 w'); ylabel(a,'截距 b'); legend(a,h,{'最小二乘解'},'Location','best');
finish(f,out,'02_objective');

% 3b. Exact descent trajectory on a constructed quadratic objective.
[f,a]=canvas(); [U,V]=meshgrid(linspace(-3,3,140),linspace(-2,2,140));
contour(a,U,V,U.^2+4*V.^2,[.1 .3 1 2 4 8 12 20],'LineColor',blue,'LineWidth',1);
P=zeros(2,13); P(:,1)=[2.6;1.6];
for k=1:12, P(:,k+1)=P(:,k)-.1*[2*P(1,k);8*P(2,k)]; end
h=plot(a,P(1,:),P(2,:),'-o','Color',rust,'MarkerFaceColor',rust,'MarkerSize',3,'LineWidth',1.3);
h0=plot(a,0,0,'p','MarkerFaceColor',teal,'MarkerEdgeColor',teal,'MarkerSize',10,'LineStyle','none');
xlabel(a,'参数 w'); ylabel(a,'参数 b'); legend(a,[h h0],{'迭代轨迹','极小点'},'Location','best');
finish(f,out,'03_contour');

% 4b. Exact log-odds relationship, not a fitted empirical model.
[f,a]=canvas(); p=linspace(.01,.99,400);
plot(a,p,log(p./(1-p)),'Color',blue,'LineWidth',1.8);
xline(a,.5,'--','Color',gray); yline(a,0,':','Color',gray);
xlabel(a,'正类概率 p'); ylabel(a,'对数几率');
finish(f,out,'04_logodds');

% 5b. Schematic, non-empirical bias-variance decomposition.
[f,a]=canvas(); c=linspace(0,1,400); bias2=1.15*exp(-4*c); v=.025+.88*c.^2;
noise=.15*ones(size(c)); total=bias2+v+noise;
plot(a,c,bias2,'--','Color',blue,'LineWidth',1.7,'DisplayName','偏差平方');
plot(a,c,v,':','Color',rust,'LineWidth',2,'DisplayName','方差');
plot(a,c,noise,'-.','Color',gray,'LineWidth',1.3,'DisplayName','不可约误差');
plot(a,c,total,'-','Color',teal,'LineWidth',2,'DisplayName','总期望预测误差');
[~,i]=min(total); plot(a,c(i),total(i),'o','MarkerFaceColor',teal,'MarkerEdgeColor',teal,'HandleVisibility','off');
xlabel(a,'模型复杂度（示意）'); ylabel(a,'期望平方误差（示意）');
xticks(a,[0 1]); xticklabels(a,{'低','高'}); legend(a,'Location','northeast');
finish(f,out,'05_bias_variance');

% 5c. Fixed synthetic sample; actual least-squares polynomial fits.
% Separate illustration from the archived numerical experiment.
[f,a]=canvas(); x=linspace(0,1,9); y=sin(2*pi*x)+[.08 -.13 .12 -.07 .18 -.15 .09 -.12 .04];
z=linspace(0,1,500); ftrue=sin(2*pi*z);
plot(a,z,ftrue,':','Color',gray,'LineWidth',1.3,'DisplayName','真实函数');
scatter(a,x,y,24,blue,'filled','DisplayName','构造训练样本');
deg=[1 3 8]; names={'一次拟合','三次拟合','八次拟合'}; colors=[blue;teal;rust]; styles={'--','-', '-.'};
for j=1:3
    [co,~,mu]=polyfit(x,y,deg(j));
    plot(a,z,polyval(co,z,[],mu),styles{j},'Color',colors(j,:),'LineWidth',1.5,'DisplayName',names{j});
end
xlabel(a,'输入 x'); ylabel(a,'响应 y'); legend(a,'Location','eastoutside'); xlim(a,[0 1]);
finish(f,out,'05_fit_shapes');

% 5d. Archived values copied exactly from tab:polynomial-compare.
[f,a]=canvas(); d=[1 3 5 8 10];
tr=[.199887 .038191 .037800 .035075 .030015];
te=[.253292 .038137 .039422 .137640 4.095677];
semilogy(a,d,tr,'-o','Color',blue,'LineWidth',1.6,'DisplayName','训练集');
semilogy(a,d,te,'--s','Color',rust,'LineWidth',1.6,'DisplayName','测试集');
set(a,'YScale','log'); xticks(a,d); xlabel(a,'多项式次数'); ylabel(a,'均方误差（对数尺度）');
legend(a,'Location','northwest'); finish(f,out,'05_polynomial_errors');

% 6b. Exact single-coefficient ridge and Lasso under x'x/n=1, x'y/n=2.
[f,a]=canvas(); lam=linspace(0,4,400);
plot(a,lam,2./(1+lam),'-','Color',blue,'LineWidth',1.8,'DisplayName','岭回归');
plot(a,lam,max(2-lam,0),'--','Color',rust,'LineWidth',1.8,'DisplayName','Lasso');
xlabel(a,'正则化强度'); ylabel(a,'估计系数'); legend(a,'Location','northeast');
finish(f,out,'06_shrinkage');

% 7b. Compute information gain for the six teaching samples.
[f,a]=canvas(); y=[1 1 1 1 0 0]; features=[1 1 1 0 0 0;1 0 0 1 0 0];
prior=binary_entropy(mean(y)); after=zeros(1,2);
for j=1:2
    for val=0:1
        idx=features(j,:)==val;
        after(j)=after(j)+mean(idx)*binary_entropy(mean(y(idx)));
    end
end
h=bar(a,1:2,[after(:),prior-after(:)],'stacked');
h(1).FaceColor=blue; h(2).FaceColor=teal;
xticks(a,1:2); xticklabels(a,{'稳定工作','房产'}); ylabel(a,'信息熵（比特）');
legend(a,{'划分后加权熵','信息增益'},'Location','northoutside','Orientation','horizontal');
ylim(a,[0 1.08]); finish(f,out,'07_split');

% 8b. Exact finite-sample bootstrap inclusion and omission probabilities.
[f,a]=canvas(); n=1:100; q=(1-1./n).^n;
plot(a,n,1-q,'-','Color',blue,'LineWidth',1.8,'DisplayName','至少入样一次');
plot(a,n,q,'--','Color',rust,'LineWidth',1.8,'DisplayName','包外概率');
yline(a,1-exp(-1),':','Color',blue,'HandleVisibility','off');
yline(a,exp(-1),':','Color',rust,'HandleVisibility','off');
xlabel(a,'原始样本数 n'); ylabel(a,'概率'); ylim(a,[0 1.05]); legend(a,'Location','best');
finish(f,out,'08_bootstrap');

% 9b. Exact classifier coefficient as a function of weighted error.
[f,a]=canvas(); err=linspace(.01,.99,400);
plot(a,err,.5*log((1-err)./err),'Color',blue,'LineWidth',1.8);
xline(a,.5,'--','Color',gray); yline(a,0,':','Color',gray);
xlabel(a,'加权错误率'); ylabel(a,'基分类器权重'); xlim(a,[0 1]);
finish(f,out,'09_alpha');

end

function [f,a] = canvas()
f=figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 15 8]);
set(f,'DefaultAxesFontName',ml_chinese_font(),'DefaultTextFontName',ml_chinese_font());
a=axes(f); hold(a,'on'); box(a,'on'); grid(a,'on');
set(a,'FontName',ml_chinese_font(),'FontSize',10,'LineWidth',0.8,'GridAlpha',0.15);
end

function finish(f,out,name)
set(findall(f,'-property','FontName'),'FontName',ml_chinese_font());
exportgraphics(f,fullfile(out,[name '.pdf']),'ContentType','vector','BackgroundColor','white');
savefig(f,fullfile(out,[name '.fig']));
close(f);
end

function h=binary_entropy(p)
if p<=0 || p>=1, h=0; else, h=-p*log2(p)-(1-p)*log2(1-p); end
end
