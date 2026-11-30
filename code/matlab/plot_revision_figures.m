function plot_revision_figures(root)
% Revised lecture 12--14 figures; all generated data are teaching examples.
out=fullfile(root,'figures','chapters'); if ~isfolder(out), mkdir(out); end
blue=[.24 .40 .55]; teal=[.18 .49 .46]; rust=[.70 .31 .22]; gray=[.47 .51 .55]; colors=[blue;rust;teal];
rng(20261130,'twister');

% C: fixed overlapping samples, actual linear fits, no test claim.
X=[randn(24,2)*.50+[-1 0];randn(24,2)*.50+[1 0];-1.4 .1]; y=[-ones(24,1);ones(25,1)];
[gx,gy]=meshgrid(linspace(-3,3,125),linspace(-2.2,2.2,125)); G=[gx(:) gy(:)]; cs=[.03 1 30];
f=multi(18,7); t=tiledlayout(f,1,3,'TileSpacing','compact','Padding','compact');
for j=1:3
 mdl=fitcsvm(X,y,'KernelFunction','linear','BoxConstraint',cs(j),'ClassNames',[-1;1],'Standardize',false);
 [pred,score]=predict(mdl,G); a=nexttile(t); hold(a,'on');
 contourf(a,gx,gy,reshape((pred+1)/2,size(gx)),[-.5 .5 1.5],'LineColor','none'); colormap(a,[.86 .92 .97;.99 .88 .84]); clim(a,[0 1]);
 z=reshape(score(:,2),size(gx)); contour(a,gx,gy,z,[0 0],'k','LineWidth',1.2);
 contour(a,gx,gy,z,[-1 1],'k--','LineWidth',.7);
 scatter(a,X(y==-1,1),X(y==-1,2),13,blue,'filled'); scatter(a,X(y==1,1),X(y==1,2),13,rust,'filled');
 axis(a,'equal'); xlim(a,[-3 3]); ylim(a,[-2.2 2.2]); xlabel(a,'特征 x_1'); ylabel(a,'特征 x_2');
 title(a,sprintf('C = %.2g\n间隔宽度 %.2f',cs(j),2/max(norm(mdl.Beta),eps)));
end
finish(f,out,'12_penalty');

% Exact radial lift: boundary z=4 corresponds to circle radius 2.
th=linspace(0,2*pi,36)'; th(end)=[]; X1=[cos(th) sin(th)]*.9; X2=[cos(th+.05) sin(th+.05)]*2.65;
f=multi(17,8); t=tiledlayout(f,1,2,'TileSpacing','compact','Padding','compact'); a=nexttile(t); hold(a,'on');
scatter(a,X1(:,1),X1(:,2),16,blue,'filled'); scatter(a,X2(:,1),X2(:,2),16,rust,'filled'); u=linspace(0,2*pi,250); plot(a,2*cos(u),2*sin(u),'k--','LineWidth',1.2);
axis(a,'equal'); xlabel(a,'特征 x_1'); ylabel(a,'特征 x_2'); title(a,'原始二维空间');
a=nexttile(t); hold(a,'on'); [xx,yy]=meshgrid(-3:.3:3); surf(a,xx,yy,4+zeros(size(xx)),'FaceColor',teal,'FaceAlpha',.20,'EdgeColor','none');
scatter3(a,X1(:,1),X1(:,2),sum(X1.^2,2),18,blue,'filled'); scatter3(a,X2(:,1),X2(:,2),sum(X2.^2,2),18,rust,'filled');
xlabel(a,'特征 x_1'); ylabel(a,'特征 x_2'); zlabel(a,'平方半径'); title(a,'映射后的水平分离'); view(a,[-35 24]); grid(a,'on'); zlim(a,[0 8]);
finish(f,out,'12_lift');

% Exact kernel matrix with fixed samples and a common color scale.
X=[-1.5 -.5;-1.2 -.2;-.8 -.5;.8 .6;1.2 .8;1.6 .4]; D=pdist2(X,X,'squaredeuclidean'); g=[.2 1 5];
f=multi(17,6.8); t=tiledlayout(f,1,3,'TileSpacing','compact','Padding','compact');
for j=1:3
 a=nexttile(t); M=exp(-g(j)*D); assert(min(eig((M+M')/2))>-1e-9); imagesc(a,M,[0 1]); axis(a,'image'); colormap(a,parula(64)); colorbar(a);
 xticks(a,1:6); yticks(a,1:6); xlabel(a,'样本编号'); ylabel(a,'样本编号'); title(a,sprintf('指数系数 %.1f',g(j)));
end
finish(f,out,'12_gram');

% Course examples: centroid 3 and four exact one-dimensional stages.
[f,a]=canvas(); x=[1 2 3 6]; u=linspace(0,7,300); J=sum((u-x').^2,1);
assert(abs(sum((x-mean(x)).^2)-14)<1e-9);
plot(a,u,J,'Color',blue,'LineWidth',1.8); plot(a,3,14,'p','MarkerSize',12,'MarkerFaceColor',rust,'MarkerEdgeColor',rust); xline(a,3,'--','Color',gray);
xlabel(a,'候选质心'); ylabel(a,'平方距离和'); text(a,3.12,17,'均值 = 3，最小值 = 14'); finish(f,out,'13_centroid');

x=[1;2;3;8;9;10]; cs={[1;2],[1;6.4],[1;6.4],[2;9]}; ls={[1;2;2;2;2;2],[1;2;2;2;2;2],[1;1;1;2;2;2],[1;1;1;2;2;2]}; vals=[150 53.2 27.28 4]; names={'初始分配','第一次更新','第二次分配','第二次更新'};
f=multi(16,10); t=tiledlayout(f,2,2,'TileSpacing','compact','Padding','compact');
for j=1:4
 a=nexttile(t); hold(a,'on'); l=ls{j}; c=cs{j}; assert(abs(sum((x-c(l)).^2)-vals(j))<1e-9);
 for k=1:2
  scatter(a,x(l==k),zeros(sum(l==k),1),40,colors(k,:),'filled'); scatter(a,c(k),.16,70,colors(k,:),'^','filled');
 end
 xlim(a,[0 11]); ylim(a,[-.18 .37]); yticks(a,[]); xlabel(a,'样本位置'); title(a,sprintf('%s：J = %.4g',names{j},vals(j)));
end
finish(f,out,'13_one_d');

% Voronoi regions with explicit fixed centers.
[f,a]=canvas(); C=[-1 -1;1 -1;0 1.3]; [gx,gy]=meshgrid(linspace(-2.6,2.6,180)); [~,idx]=min(pdist2([gx(:) gy(:)],C),[],2);
contourf(a,gx,gy,reshape(idx,size(gx)),[.5 1.5 2.5 3.5],'LineColor','none'); colormap(a,[.85 .91 .96;.98 .87 .83;.84 .94 .91]); clim(a,[1 3]);
voronoi(a,C(:,1),C(:,2),'k-'); hold(a,'on');
for k=1:3, scatter(a,C(k,1),C(k,2),75,colors(k,:),'p','filled'); text(a,C(k,1)+.1,C(k,2)+.12,sprintf('中心 %d',k)); end
axis(a,'equal'); xlim(a,[-2.6 2.6]); ylim(a,[-2.6 2.6]); xlabel(a,'特征 x_1'); ylabel(a,'特征 x_2'); finish(f,out,'13_voronoi');

% Four-point decomposition, explicit exact values.
x=[0;2;8;10]; c=[1;9]; ids=[1;1;2;2]; T=sum((x-mean(x)).^2); W=sum((x-c(ids)).^2); B=sum(2*(c-mean(x)).^2); assert(T==68&&W==4&&B==64&&T==W+B);
f=multi(15,7); t=tiledlayout(f,1,2,'TileSpacing','compact','Padding','compact'); a=nexttile(t); hold(a,'on');
for k=1:2, scatter(a,x(ids==k),zeros(2,1),50,colors(k,:),'filled'); scatter(a,c(k),.15,80,colors(k,:),'^','filled'); end
xline(a,5,'--','Color',gray); text(a,5,.28,'总体均值 5','HorizontalAlignment','center'); xlim(a,[-.8 10.8]); ylim(a,[-.15 .5]); yticks(a,[]); xlabel(a,'样本位置'); title(a,'样本与簇中心');
a=nexttile(t); h=bar(a,[T W B]); h.FaceColor='flat'; h.CData=[gray;blue;teal]; xticklabels(a,{'总平方和','簇内平方和','簇间平方和'}); ylabel(a,'平方和'); ylim(a,[0 80]); text(a,1:3,[T W B]+2,{'68','4','64'},'HorizontalAlignment','center'); title(a,'总变异 = 簇内 + 簇间'); finish(f,out,'14_four_points');

% K-means++ probabilities, no random sample drawn.
f=multi(17,7); t=tiledlayout(f,1,3,'TileSpacing','compact','Padding','compact'); x=[0 1 2 7 8 9]; starts=[0 2 8];
for j=1:3
 a=nexttile(t); p=(x-starts(j)).^2; p=p/sum(p); h=bar(a,1:6,100*p,'FaceColor',teal); xticks(a,1:6); xticklabels(a,string(x)); xlabel(a,'候选样本位置'); ylabel(a,'选中概率（%）'); ylim(a,[0 55]); title(a,sprintf('首个中心 = %d',starts(j))); assert(abs(sum(p)-1)<1e-12);
end
finish(f,out,'14_plus_prob');

% Silhouette: draw distances to every point, not merely to centroids.
[f,a]=canvas(); X=[0 0;-.45 .4;-.35 -.55;.35 .2;2.2 .2;2.6 .6;2.5 -.4;-.2 2.5;.3 2.7;-.7 2.4]; y=[ones(4,1);2*ones(3,1);3*ones(3,1)]; q=X(1,:); d=sqrt(sum((X-q).^2,2)); av=mean(d(2:4)); bv=min(mean(d(5:7)),mean(d(8:10))); si=(bv-av)/max(av,bv);
for k=1:3
 ii=find(y==k); for j=ii', if j~=1, plot(a,[q(1) X(j,1)],[q(2) X(j,2)],'--','Color',colors(k,:),'LineWidth',.7); end, end
 scatter(a,X(ii,1),X(ii,2),45,colors(k,:),'filled','DisplayName',sprintf('簇 %d',k));
end
scatter(a,0,0,100,'k','p','filled'); text(a,.06,-.16,'待评价样本'); axis(a,'equal'); xlim(a,[-1 3]); ylim(a,[-.9 3.1]); xlabel(a,'特征 x_1'); ylabel(a,'特征 x_2'); title(a,sprintf('a(i) = %.2f，b(i) = %.2f，s(i) = %.2f',av,bv,si));
finish(f,out,'14_silhouette_geometry');

% Independent 300-point experiment using the course's centers and scale.
rng(42,'twister'); X=.85*randn(300,2)+repelem([-4 -1;0 4;4 -1],100,1); T=sum(sum((X-mean(X)).^2)); K=1:7; W=zeros(1,7); S=nan(1,7); CH=nan(1,7); D=squareform(pdist(X));
for k=K
 [idx,C,sumd]=kmeans(X,k,'Start','plus','Replicates',20,'MaxIter',100,'EmptyAction','singleton'); W(k)=sum(sumd);
 if k>1
  v=zeros(300,1); for i=1:300
   same=idx==idx(i); same(i)=false; if ~any(same), continue; end
   aa=mean(D(i,same)); bb=inf; for l=1:k, if l~=idx(i)&&any(idx==l), bb=min(bb,mean(D(i,idx==l))); end, end
   if isfinite(bb)&&max(aa,bb)>0, v(i)=(bb-aa)/max(aa,bb); end
  end
  S(k)=mean(v); CH(k)=((T-W(k))/(k-1))/(W(k)/(300-k));
 end
end
f=multi(18,7); t=tiledlayout(f,1,3,'TileSpacing','compact','Padding','compact'); a=nexttile(t); plot(a,K,W,'-o','Color',blue,'LineWidth',1.5); xlabel(a,'簇数 K'); ylabel(a,'簇内平方和'); title(a,'肘部法'); grid(a,'on');
a=nexttile(t); plot(a,K(2:end),S(2:end),'-o','Color',teal,'LineWidth',1.5); xlabel(a,'簇数 K'); ylabel(a,'平均轮廓系数'); ylim(a,[-1 1]); title(a,'轮廓评价'); grid(a,'on');
a=nexttile(t); plot(a,K(2:end),CH(2:end),'-o','Color',rust,'LineWidth',1.5); xlabel(a,'簇数 K'); ylabel(a,'CH 指数'); title(a,'簇间与簇内变异'); grid(a,'on'); finish(f,out,'14_selection');

% Actual double-moon fits (separate from the course's Python sample).
rng(43,'twister'); th=linspace(0,pi,150)'; X=[cos(th) sin(th);1-cos(th) .5-sin(th)]+.04*randn(300,2);
[id1,C]=kmeans(X,2,'Start','plus','Replicates',20,'EmptyAction','singleton'); id2=dbscan(X,.20,5);
f=multi(15,7); t=tiledlayout(f,1,2,'TileSpacing','compact','Padding','compact');
for j=1:2
 a=nexttile(t); hold(a,'on'); if j==1, idx=id1; name='K-means 聚类'; else, idx=id2; name='DBSCAN 聚类'; end
 labs=unique(idx); pal=lines(max(1,numel(labs))); for k=1:numel(labs), ii=idx==labs(k); col=pal(k,:); if labs(k)==-1, col=gray; end; scatter(a,X(ii,1),X(ii,2),12,col,'filled'); end
 if j==1, scatter(a,C(:,1),C(:,2),70,'k','x','LineWidth',1.5); end
 axis(a,'equal'); xlim(a,[-1.3 2.3]); ylim(a,[-.8 1.3]); xlabel(a,'特征 x_1'); ylabel(a,'特征 x_2'); title(a,name);
end
finish(f,out,'14_moons');
end

function f=multi(w,h)
f=figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 w h]);
set(f,'DefaultAxesFontName',ml_chinese_font(),'DefaultTextFontName',ml_chinese_font(),'DefaultAxesFontSize',10);
end
function [f,a]=canvas()
f=multi(15,8); a=axes(f); hold(a,'on'); grid(a,'on'); box(a,'on'); set(a,'GridAlpha',.15);
end
function finish(f,out,id)
set(findall(f,'-property','FontName'),'FontName',ml_chinese_font());
exportgraphics(f,fullfile(out,[id '.pdf']),'ContentType','vector','BackgroundColor','white');
savefig(f,fullfile(out,[id '.fig'])); close(f);
end
