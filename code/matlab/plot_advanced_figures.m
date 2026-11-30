function plot_advanced_figures(root)
% Chapters 11--15: deterministic teaching examples and actual model fits.
out=fullfile(root,'figures','chapters'); if ~isfolder(out), mkdir(out); end
blue=[.24 .40 .55]; teal=[.18 .49 .46]; rust=[.70 .31 .22]; gray=[.47 .51 .55];
colors=[blue;rust;teal; .58 .39 .70; .70 .62 .23; .37 .65 .75];
rng(20261130,'twister');
% 11: dual lower bound, support vectors, and feasible dual slice.
[f,a]=canvas(); z=linspace(0,4,300);
plot(a,z,z-z.^2/4,'Color',teal,'LineWidth',1.8); yline(a,1,'--','Color',gray);
plot(a,2,1,'o','MarkerFaceColor',rust,'MarkerEdgeColor',rust);
xlabel(a,'拉格朗日乘子'); ylabel(a,'对偶下界'); text(a,2.05,.87,'最优值 = 1');
finish(f,out,'11_dual_bound');
f=multi(15,7); t=tiledlayout(f,1,2,'TileSpacing','compact','Padding','compact');
a=nexttile(t); hold(a,'on'); scatter(a,[1 2],[0 0],65,rust,'filled'); scatter(a,-1,0,65,blue,'filled');
scatter(a,[-1 1],[0 0],150,'k','LineWidth',1.1); xline(a,0,'k-'); xline(a,-1,'--','Color',gray); xline(a,1,'--','Color',gray);
xlim(a,[-2.3 2.6]); ylim(a,[-1 1]); xlabel(a,'特征 x_1'); ylabel(a,'特征 x_2'); title(a,'边界与支持向量');
a=nexttile(t); yyaxis(a,'left'); bar(a,1:3,[.5 .5 0],.45,'FaceColor',teal); ylabel(a,'乘子'); ylim(a,[0 .7]); yyaxis(a,'right'); plot(a,1:3,[1 1 2],'-o','Color',rust,'LineWidth',1.3); ylim(a,[0 2.5]); ylabel(a,'函数间隔'); xticks(a,1:3); xlabel(a,'样本编号'); title(a,'乘子与间隔');
finish(f,out,'11_support');
[f,a]=canvas(); [U,V]=meshgrid(linspace(0,.9,160),linspace(0,.7,150)); Z=2*(U+V)-(2*U+3*V).^2/2;
contourf(a,U,V,Z,18,'LineColor','none'); colormap(a,parula); colorbar(a);
plot(a,.5,0,'p','MarkerSize',13,'MarkerFaceColor',rust,'MarkerEdgeColor','k'); xlabel(a,'乘子 u'); ylabel(a,'乘子 v'); title(a,'对偶目标等高线');
finish(f,out,'11_dual_surface');

% 12: slack, losses, RBF and actual kernel fits.
[f,a]=canvas(); m=[1.5 1 .6 0 -.5]; xi=max(0,1-m);
scatter(a,m,1:5,55,rust,'filled'); xline(a,0,'k-'); xline(a,1,'--','Color',gray);
for i=1:5
 if xi(i)>0, plot(a,[m(i),1],[i,i],'-','Color',teal,'LineWidth',1.5); end
 text(a,m(i),i+.18,sprintf('松弛量 %.1f',xi(i)),'HorizontalAlignment','center','FontSize',9);
end
xlim(a,[-1 2]); ylim(a,[.5 5.6]); yticks(a,1:5); yticklabels(a,{'间隔外','间隔上','间隔内','决策边界','错分'}); xlabel(a,'函数间隔'); finish(f,out,'12_slack');
[f,a]=canvas(); m=linspace(-3,3,500);
plot(a,m,max(0,1-m),'Color',teal,'LineWidth',1.8,'DisplayName','合页损失');
plot(a,m,log1p(exp(-m)),'--','Color',blue,'LineWidth',1.8,'DisplayName','对数损失');
stairs(a,[-3 0 0 3],[1 1 0 0],':','Color',rust,'LineWidth',1.8,'DisplayName','零一损失');
xlabel(a,'函数间隔'); ylabel(a,'损失'); legend(a,'Location','northeast'); finish(f,out,'12_losses');
[f,a]=canvas(); d=linspace(0,3,300); g=[.2 1 5];
for j=1:3, plot(a,d,exp(-g(j)*d.^2),'Color',colors(j,:),'LineWidth',1.6,'DisplayName',sprintf('指数系数 %.1f',g(j))); end
xlabel(a,'样本距离'); ylabel(a,'高斯核相似度'); legend(a,'Location','northeast'); finish(f,out,'12_rbf');
[X,y]=rings(70); [Xt,yt]=rings(100); [gx,gy]=meshgrid(linspace(-2,2,130)); G=[gx(:),gy(:)];
f=multi(18,7); t=tiledlayout(f,1,3,'TileSpacing','compact','Padding','compact');
names={'线性核','二次多项式核','高斯核'}; kernels={'linear','polynomial','gaussian'};
for j=1:3
 args={'KernelFunction',kernels{j},'BoxConstraint',1,'Standardize',true,'ClassNames',[-1;1]};
 if j==2, args=[args {'PolynomialOrder',2}]; elseif j==3, args=[args {'KernelScale',.8}]; end
 mdl=fitcsvm(X,y,args{:}); pg=predict(mdl,G); acc=mean(predict(mdl,Xt)==yt);
 a=nexttile(t); regions(a,gx,gy,pg,X,y,blue,rust); title(a,sprintf('%s\n测试准确率 %.1f%%',names{j},100*acc));
end
finish(f,out,'12_kernels');

% 13: metric geometry, mean objective, Lloyd iterations and exact 1-D example.
[f,a]=canvas(); th=linspace(0,2*pi,401);
for j=1:3
 q=[1 2 inf]; v=[cos(th);sin(th)]; if isinf(q(j)), rr=max(abs(v),[],1); else, rr=sum(abs(v).^q(j),1).^(1/q(j)); end
 u=v./rr; labels={'曼哈顿距离','欧氏距离','切比雪夫距离'};
 plot(a,u(1,:),u(2,:),'Color',colors(j,:),'LineWidth',1.6,'DisplayName',labels{j});
end
axis(a,'equal'); xlim(a,[-1.2 1.2]); ylim(a,[-1.2 1.2]); xlabel(a,'特征 x_1'); ylabel(a,'特征 x_2'); legend(a,'Location','eastoutside'); finish(f,out,'13_distance');
[f,a]=canvas(); x=[1 2 3 5 9]; u=linspace(0,10,300); J=sum((u-x').^2,1);
plot(a,u,J,'Color',blue,'LineWidth',1.8); plot(a,mean(x),sum((x-mean(x)).^2),'p','MarkerSize',12,'MarkerFaceColor',rust,'MarkerEdgeColor',rust); xline(a,mean(x),'--','Color',gray); xlabel(a,'候选中心'); ylabel(a,'平方距离和'); text(a,4.15,50,'均值 = 4'); finish(f,out,'13_centroid');
X=clusters(); init=X([1 8 45],:); [C,H,CS,LS]=lloyd(X,init,25);
f=multi(18,7); t=tiledlayout(f,1,3,'TileSpacing','compact','Padding','compact');
ix=[1,min(2,numel(H)),numel(H)];
for j=1:3
 a=nexttile(t); clusterplot(a,X,LS{ix(j)},CS{ix(j)},colors); title(a,sprintf('第 %d 次更新\n簇内平方和 %.1f',ix(j)-1,H(ix(j))));
end
finish(f,out,'13_iterations');
x=[1;2;3;8;9;10]; centers={[1;3],[1.5;7.5],[2;9]}; labels={[1;1;2;2;2;2],[1;1;2;2;2;2],[1;1;1;2;2;2]}; vals=[111 29.5 4];
f=multi(18,6.3); t=tiledlayout(f,1,3,'TileSpacing','compact','Padding','compact');
for j=1:3
 a=nexttile(t); hold(a,'on'); l=labels{j}; c=centers{j}; assert(abs(sum((x-c(l)).^2)-vals(j))<1e-9);
 for k=1:2, scatter(a,x(l==k),zeros(sum(l==k),1),40,colors(k,:),'filled'); scatter(a,c(k),.16,75,colors(k,:),'^','filled'); end
 xlim(a,[0 11]); ylim(a,[-.25 .45]); yticks(a,[]); xlabel(a,'样本位置'); title(a,sprintf('更新 %d 次\n簇内平方和 %.1f',j-1,vals(j)));
end
finish(f,out,'13_one_d');

% 14: multi-start quality evaluation on one fixed data set.
X=clusters(); TSS=sum(sum((X-mean(X)).^2)); K=1:6; W=zeros(size(K)); S=nan(size(K)); D=squareform(pdist(X));
for k=K
 [idx,C,sumd]=kmeans(X,k,'Start','plus','Replicates',8,'MaxIter',100,'EmptyAction','singleton');
 W(k)=sum(sumd); if k>1, S(k)=mean(silvals(D,idx,k)); end
end
[f,a]=canvas(); b=bar(a,K,[W(:),TSS-W(:)],'stacked'); b(1).FaceColor=blue; b(2).FaceColor=teal; xlabel(a,'簇数 K'); ylabel(a,'平方和'); legend(a,{'簇内平方和','簇间平方和'},'Location','southoutside','Orientation','horizontal'); finish(f,out,'14_decomposition');
init1=X([1 5 10],:); init2=plusinit(X,3); [~,H1]=lloyd(X,init1,35); [~,H2]=lloyd(X,init2,35);
f=multi(18,7); t=tiledlayout(f,1,3,'TileSpacing','compact','Padding','compact');
for j=1:2
 a=nexttile(t); hold(a,'on'); scatter(a,X(:,1),X(:,2),9,gray,'filled'); if j==1, cc=init1; title(a,'集中式初始化'); else, cc=init2; title(a,'K-means++ 初始化'); end
 scatter(a,cc(:,1),cc(:,2),80,rust,'p','filled'); axis(a,'equal'); xlabel(a,'特征 x_1'); ylabel(a,'特征 x_2');
end
a=nexttile(t); hold(a,'on'); plot(a,0:numel(H1)-1,H1,'-o','Color',blue,'MarkerSize',3); plot(a,0:numel(H2)-1,H2,'--s','Color',teal,'MarkerSize',3); xlabel(a,'更新次数'); ylabel(a,'簇内平方和'); legend(a,{'集中式','K-means++'},'Location','best'); title(a,'目标下降');
finish(f,out,'14_initialization');
f=multi(16,7); t=tiledlayout(f,1,2,'TileSpacing','compact','Padding','compact'); a=nexttile(t); plot(a,K,W,'-o','Color',blue,'LineWidth',1.6); grid(a,'on'); xlabel(a,'簇数 K'); ylabel(a,'簇内平方和'); title(a,'肘部法'); a=nexttile(t); plot(a,K(2:end),S(2:end),'-o','Color',teal,'LineWidth',1.6); grid(a,'on'); xlabel(a,'簇数 K'); ylabel(a,'平均轮廓系数'); ylim(a,[-1 1]); title(a,'轮廓评价'); finish(f,out,'14_selection');
[R,~]=rings(90); f=multi(15,7); t=tiledlayout(f,1,2,'TileSpacing','compact','Padding','compact');
for j=1:2
 if j==1, Z=X; k=3; name='紧密簇'; else, Z=R; k=2; name='同心圆'; end
 [idx,C]=kmeans(Z,k,'Replicates',8,'Start','plus','EmptyAction','singleton'); a=nexttile(t); clusterplot(a,Z,idx,C,colors); title(a,name);
end
finish(f,out,'14_shapes');

% 15: exact neighbors, metric geometry, actual classifiers/regressors, dimension.
[f,a]=canvas(); X=[1 1;2 1;1 2;4 4;5 4;4 5]; y=[0;0;0;1;1;1]; q=[2 2]; scatter(a,X(y==0,1),X(y==0,2),55,blue,'filled'); scatter(a,X(y==1,1),X(y==1,2),55,rust,'filled'); scatter(a,q(1),q(2),85,teal,'p','filled'); th=linspace(0,2*pi,200); plot(a,q(1)+sqrt(2)*cos(th),q(2)+sqrt(2)*sin(th),'--','Color',gray); for j=1:3, plot(a,[q(1) X(j,1)],[q(2) X(j,2)],'-','Color',gray); end
axis(a,'equal'); xlim(a,[0 5.8]); ylim(a,[0 5.8]); xlabel(a,'特征 x_1'); ylabel(a,'特征 x_2'); text(a,2.15,2.1,'待预测点'); finish(f,out,'15_neighbors');
[f,a]=canvas(); v=[cos(th);sin(th)]; L=chol([1 .72;.72 1],'lower'); u=L*v;
plot(a,v(1,:),v(2,:),'--','Color',blue,'LineWidth',1.8,'DisplayName','欧氏等距边界'); plot(a,u(1,:),u(2,:),'-','Color',rust,'LineWidth',1.8,'DisplayName','马氏等距边界'); axis(a,'equal'); xlim(a,[-1.3 1.3]); ylim(a,[-1.3 1.3]); xlabel(a,'特征 x_1'); ylabel(a,'特征 x_2'); legend(a,'Location','eastoutside'); finish(f,out,'15_metric');
rng(81,'twister'); X=rand(110,2)*4-2; y=2*(X(:,2)>.6*sin(2.4*X(:,1)))-1; flip=randperm(110,12); y(flip)=-y(flip);
[gx,gy]=meshgrid(linspace(-2,2,140)); G=[gx(:),gy(:)]; f=multi(18,7); t=tiledlayout(f,1,3,'TileSpacing','compact','Padding','compact'); ks=[1 7 25];
for j=1:3, mdl=fitcknn(X,y,'NumNeighbors',ks(j),'Distance','euclidean'); pg=predict(mdl,G); a=nexttile(t); regions(a,gx,gy,pg,X,y,blue,rust); title(a,sprintf('近邻数 K = %d',ks(j))); end
finish(f,out,'15_boundaries');
[f,a]=canvas(); x=linspace(0,1,40)'; y=sin(2*pi*x)+.22*randn(size(x)); z=linspace(0,1,400)'; [~,ord]=sort(abs(z-x'),2); scatter(a,x,y,18,gray,'filled','DisplayName','构造样本'); plot(a,z,sin(2*pi*z),':','Color',gray,'LineWidth',1.4,'DisplayName','真实函数');
for j=1:2, k=[3 15]; pred=mean(y(ord(:,1:k(j))),2); plot(a,z,pred,'Color',colors(j,:),'LineWidth',1.5,'DisplayName',sprintf('近邻数 K = %d',k(j))); end
xlabel(a,'输入 x'); ylabel(a,'响应 y'); legend(a,'Location','best'); finish(f,out,'15_regression');
[f,a]=canvas(); p=1:100; plot(a,p,0.1.^(1./p),'Color',teal,'LineWidth',1.8); xlabel(a,'空间维数 p'); ylabel(a,'所需相对边长'); ylim(a,[0 1.05]); finish(f,out,'15_dimension');
end

function f=multi(w,h)
f=figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 w h]);
set(f,'DefaultAxesFontName',ml_chinese_font(),'DefaultTextFontName',ml_chinese_font(),'DefaultAxesFontSize',9);
end
function [f,a]=canvas()
f=multi(15,8); a=axes(f); hold(a,'on'); grid(a,'on'); box(a,'on'); set(a,'GridAlpha',.15);
end
function finish(f,out,id)
set(findall(f,'-property','FontName'),'FontName',ml_chinese_font());
exportgraphics(f,fullfile(out,[id '.pdf']),'ContentType','vector','BackgroundColor','white'); savefig(f,fullfile(out,[id '.fig'])); close(f);
end
function [X,y]=rings(n)
y=[-ones(n,1);ones(n,1)]; theta=2*pi*rand(2*n,1); r=[.65+.06*randn(n,1);1.45+.09*randn(n,1)]; X=[r.*cos(theta),r.*sin(theta)]+.09*randn(2*n,2);
end
function X=clusters()
X=[.45*randn(45,2)+[0 0];.48*randn(45,2)+[3.8 3.5];.48*randn(45,2)+[0 3.8]];
end
function regions(a,gx,gy,pg,X,y,blue,rust)
contourf(a,gx,gy,reshape((pg+1)/2,size(gx)),[-.5 .5 1.5],'LineColor','none'); colormap(a,[.86 .92 .97;.99 .88 .84]); clim(a,[0 1]); hold(a,'on');
if min(pg)<max(pg), contour(a,gx,gy,reshape(pg,size(gx)),[0 0],'k','LineWidth',.9); end
scatter(a,X(y==-1,1),X(y==-1,2),10,blue,'filled'); scatter(a,X(y==1,1),X(y==1,2),10,rust,'filled'); axis(a,'equal'); xlim(a,[min(gx(:)) max(gx(:))]); ylim(a,[min(gy(:)) max(gy(:))]); xlabel(a,'特征 x_1'); ylabel(a,'特征 x_2');
end
function clusterplot(a,X,idx,C,colors)
hold(a,'on'); for k=1:size(C,1), scatter(a,X(idx==k,1),X(idx==k,2),13,colors(k,:),'filled'); end
scatter(a,C(:,1),C(:,2),75,'k','x','LineWidth',1.7); axis(a,'equal'); xlim(a,[min(X(:,1))-.35 max(X(:,1))+.35]); ylim(a,[min(X(:,2))-.35 max(X(:,2))+.35]); xlabel(a,'特征 x_1'); ylabel(a,'特征 x_2');
end
function [C,H,CS,LS]=lloyd(X,C,T)
[d,idx]=min(pdist2(X,C,'squaredeuclidean'),[],2); H=sum(d); CS={C}; LS={idx};
for t=1:T
 new=C; for k=1:size(C,1), if any(idx==k), new(k,:)=mean(X(idx==k,:),1); end, end
 [d,newidx]=min(pdist2(X,new,'squaredeuclidean'),[],2);
 H(end+1)=sum(d); assert(H(end)<=H(end-1)+1e-8);
 CS{end+1}=new; LS{end+1}=newidx; stable=isequal(idx,newidx)&&norm(new-C,'fro')<1e-10; C=new; idx=newidx; if stable, break; end
end
end
function C=plusinit(X,k)
C=X(randi(size(X,1)),:);
for j=2:k
 d=min(pdist2(X,C,'squaredeuclidean'),[],2); assert(sum(d)>0); i=find(cumsum(d)>rand*sum(d),1); if isempty(i), i=find(d>0,1,'last'); end; C(j,:)=X(i,:);
end
end
function s=silvals(D,idx,k)
s=zeros(size(idx));
for i=1:numel(idx)
 same=idx==idx(i); same(i)=false; if ~any(same), continue; end
 a=mean(D(i,same)); b=inf; for j=1:k, if j~=idx(i)&&any(idx==j), b=min(b,mean(D(i,idx==j))); end, end
 if isfinite(b)&&max(a,b)>0, s(i)=(b-a)/max(a,b); end
end
end
