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
xlabel(a,'Feature x (hours)'); ylabel(a,'Response y (score)');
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
xlabel(a,'Feature x'); ylabel(a,'Response y');
legend(a,[h1 h2],{'Least-squares fit','Observations'},'Location','northwest');
finish(f,out,'02_residuals');

% 3. Exact iteration recurrence for f(x)=(x-3)^2, x0=1.
[f,a] = canvas(); k=0:12;
eta = [0.05 0.2 1.05]; cols = [gray;teal;rust]; sty = {'--','-',':'};
for i=1:numel(eta)
    e = 2*abs(1-2*eta(i)).^k;
    semilogy(a,k,e,sty{i},'Color',cols(i,:),'LineWidth',1.8,...
        'DisplayName',sprintf('eta = %.2f',eta(i)));
end
set(a,'YScale','log');
xlabel(a,'Iteration k'); ylabel(a,'Absolute error |x_k - 3|');
legend(a,'Location','best'); finish(f,out,'03_convergence');

% 4. Binary cross-entropy for y=0 and y=1.
[f,a] = canvas(); p=linspace(0.005,0.995,400);
plot(a,p,-log(1-p),'--','Color',blue,'LineWidth',1.8,'DisplayName','y = 0');
plot(a,p,-log(p),'-','Color',rust,'LineWidth',1.8,'DisplayName','y = 1');
xlabel(a,'Predicted probability p'); ylabel(a,'Cross-entropy loss');
legend(a,'Location','north'); xlim(a,[0 1]); finish(f,out,'04_cross_entropy');

% 5. Exactly five folds; no independent test samples in the grid.
[f,a] = canvas(); M=eye(5);
imagesc(a,M,[0 1]); colormap(a,[0.81 0.87 0.92; teal]);
set(a,'YDir','reverse','XTick',1:5,'YTick',1:5,'XLim',[0.5 5.5],'YLim',[0.5 5.5]);
for i=1:5
    for j=1:5
        if i==j, word='Valid'; c=[1 1 1]; else, word='Train'; c=[0.15 0.24 0.31]; end
        text(a,j,i,word,'HorizontalAlignment','center','Color',c,'FontSize',9);
    end
end
grid(a,'off'); xlabel(a,'Fold'); ylabel(a,'Validation round');
finish(f,out,'05_cross_validation');

% 6. Unit L1 and L2 norm boundaries (not fitted coefficient estimates).
[f,a] = canvas(); t=linspace(0,2*pi,401);
plot(a,cos(t),sin(t),'-','Color',blue,'LineWidth',1.8,'DisplayName','L2 unit boundary');
plot(a,[1 0 -1 0 1],[0 1 0 -1 0],'--','Color',rust,'LineWidth',1.8,'DisplayName','L1 unit boundary');
axis(a,'equal'); xlim(a,[-1.25 1.25]); ylim(a,[-1.25 1.25]);
xlabel(a,'Coefficient w_1'); ylabel(a,'Coefficient w_2');
legend(a,'Location','southoutside','Orientation','horizontal');
finish(f,out,'06_penalties');

% 7. Binary impurity, entropy in bits with 0 log 0 defined as zero.
[f,a] = canvas(); p=linspace(0,1,401); H=zeros(size(p));
q=p(2:end-1); H(2:end-1)=-q.*log2(q)-(1-q).*log2(1-q);
plot(a,p,H,'-','Color',blue,'LineWidth',1.8,'DisplayName','Entropy (bits)');
plot(a,p,2*p.*(1-p),'--','Color',teal,'LineWidth',1.8,'DisplayName','Gini impurity');
xlabel(a,'Positive-class proportion p'); ylabel(a,'Node impurity');
legend(a,'Location','best'); xlim(a,[0 1]); finish(f,out,'07_impurity');

% 8. Relative ensemble variance under common variance/correlation.
[f,a] = canvas(); B=1:100; rho=[0 0.25 0.75]; cols=[teal;blue;rust]; sty={'-','--',':'};
for i=1:numel(rho)
    plot(a,B,rho(i)+(1-rho(i))./B,sty{i},'Color',cols(i,:),'LineWidth',1.8,...
        'DisplayName',sprintf('rho = %.2f',rho(i)));
end
xlabel(a,'Number of learners B'); ylabel(a,'Relative variance');
legend(a,'Location','best'); ylim(a,[0 1.05]); finish(f,out,'08_ensemble_variance');

% 9. One AdaBoost update using the exact chapter equations.
[f,a] = canvas(); w=ones(5,1)/5; margin=[1;1;1;1;-1];
err=sum(w(margin<0)); alpha=0.5*log((1-err)/err);
next=w.*exp(-alpha*margin); next=next/sum(next);
assert(abs(sum(next)-1)<1e-12 && abs(next(5)-0.5)<1e-12);
h=bar(a,1:5,[w next],'grouped'); h(1).FaceColor=blue; h(2).FaceColor=rust;
xticks(a,1:5); xticklabels(a,{'1','2','3','4','5 (wrong)'});
xlabel(a,'Sample'); ylabel(a,'Normalized weight'); ylim(a,[0 0.6]);
legend(a,{'Before update','After update'},'Location','northwest');
finish(f,out,'09_reweight');
end

function [f,a] = canvas()
f=figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 15 8]);
a=axes(f); hold(a,'on'); box(a,'on'); grid(a,'on');
set(a,'FontName','DejaVu Sans','FontSize',10,'LineWidth',0.8,'GridAlpha',0.15);
end

function finish(f,out,name)
exportgraphics(f,fullfile(out,[name '.pdf']),'ContentType','vector','BackgroundColor','white');
savefig(f,fullfile(out,[name '.fig']));
close(f);
end
