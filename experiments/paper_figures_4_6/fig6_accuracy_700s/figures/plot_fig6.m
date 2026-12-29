function figs = plot_fig6
%PLOT_FIG6 Recreate the two Fig. 6 panels and the stacked figure.
%   Run plot_fig6 in MATLAB with curves.csv beside this file.
%   All outputs are written next to the script. Sizes are in points.
folder = fileparts(mfilename('fullpath'));
T = readtable(fullfile(folder,'curves.csv'),'Delimiter',',', ...
    'VariableNamingRule','preserve');

% Style shared by the individual panels and the combined figure.
s.font = 'Times New Roman';
s.tick = 14;
s.label = 15.4;
s.legend = 14;
s.caption = 17;
s.line = 1.95;
s.names = {'PDD','DU-PDD','MDU-PDD'};
s.rgb = [255 0 0; 0 0 255; 54 117 87]/255;
s.xmax = 700;
s.yticks = {10:10:90,48:2:62};
s.ylabel = {'Global Accuracy (%)','Local average accuracy (%)'};
s.captions = {'(a) Test accuracy of the global model versus training time.', ...
    '(b) Test accuracy of local models versus training time.'};

% Keep all recorded values, even those outside the visible time window.
for k = 1:numel(s.names)
    rows = strcmp(T.method,s.names{k});
    data(k).method = s.names{k}; %#ok<AGROW>
    data(k).round = T.round(rows);
    data(k).time_s = T.modeled_time_s(rows);
    data(k).global_pct = T.global_accuracy_percent(rows);
    data(k).local_raw_pct = T.local_accuracy_percent(rows);
    data(k).local_ma5_pct = T.local_trailing5_percent(rows);
    data(k).selected_count = T.selected_count(rows);
    t = data(k).time_s;
    assert(isequal(data(k).round,(0:numel(t)-1)') && t(1)==0 && ...
        all(diff(t)>0) && t(end)>=s.xmax,'Invalid round or time range.');
    ma5 = movmean(data(k).local_raw_pct,[4 0],'Endpoints','shrink');
    assert(all(abs(ma5-data(k).local_ma5_pct)<1e-10), ...
        'Local curve differs from the original trailing five-round mean.');
end
save(fullfile(folder,'fig6_data.mat'),'data','-v7');

files = {'Fig6a_global','Fig6b_local','Fig6_combined'};
figs = gobjects(1,3);
% The axes have identical physical dimensions in all three files.
page = [444 333];
frame = [51 44.25 374.25 276.75];
for j = 1:2
    figs(j) = makePage(files{j},page);
    plotPanel(figs(j),page,frame,j,s,data);
    writeFigure(figs(j),fullfile(folder,files{j}));
end

% Leave the overall figure number and caption to the manuscript.
page = [444 720];
figs(3) = makePage(files{3},page);
for j = 1:2
    dy = (2-j)*361.5;
    plotPanel(figs(3),page,frame+[0 25.5+dy 0 0],j,s,data);
    rect = [0 2.25+dy page(1) 24]./[page page];
    annotation(figs(3),'textbox',rect,'String',s.captions{j}, ...
        'LineStyle','none','Interpreter','none','FontName',s.font, ...
        'FontSize',s.caption,'FontWeight','normal','Color','k', ...
        'HorizontalAlignment','center','VerticalAlignment','middle', ...
        'Margin',0,'FitBoxToText','off');
end
writeFigure(figs(3),fullfile(folder,files{3}));
end

function f = makePage(name,page)
f = figure('Name',name,'NumberTitle','off','Color','w', ...
    'Units','points','Position',[48 48 page], ...
    'Renderer','painters','InvertHardcopy','off');
set(f,'PaperUnits','inches','PaperSize',page/72, ...
    'PaperPositionMode','manual','PaperPosition',[0 0 page/72]);
end

function plotPanel(f,page,frame,j,s,data)
fields = {'global_pct','local_ma5_pct'};
ticks = s.yticks{j};
ax = axes('Parent',f,'Tag',fields{j},'Units','normalized', ...
    'Position',frame./[page page],'Box','on','Layer','bottom', ...
    'TickDir','in','TickLength',[.009 .009],'LineWidth',.6, ...
    'Color','w','XColor',[.09 .09 .09],'YColor',[.09 .09 .09], ...
    'FontUnits','points','FontName',s.font,'FontWeight','normal', ...
    'FontSize',s.tick,'TickLabelInterpreter','none', ...
    'XGrid','on','YGrid','on','GridColor',[1 1 1]*223/255, ...
    'GridAlpha',1,'GridLineStyle','-');
hold(ax,'on');
h = gobjects(1,numel(data));
for k = 1:numel(data)
    % Clip at the 700 s axis edge. Do not invent a new measurement.
    h(k) = plot(ax,data(k).time_s,data(k).(fields{j}), ...
        'Color',s.rgb(k,:),'LineWidth',s.line,'LineStyle','-', ...
        'Clipping','on','Tag',s.names{k},'DisplayName',s.names{k});
end
set(ax,'XLim',[0 s.xmax],'XTick',0:100:s.xmax, ...
    'YLim',ticks([1 end]),'YTick',ticks);
args = {'Interpreter','none','FontName',s.font,'FontUnits','points', ...
    'FontSize',s.label,'FontWeight','normal','Color',[0 0 0]};
xlabel(ax,'Training time (s)',args{:});
ylabel(ax,s.ylabel{j},args{:});
lg = legend(ax,h,s.names,'Location','southeast','Box','on', ...
    'FontName',s.font,'FontSize',s.legend,'FontWeight','normal', ...
    'Interpreter','none','Color','w','EdgeColor',[.15 .15 .15], ...
    'LineWidth',.6,'AutoUpdate','off');
lg.ItemTokenSize = [30 20];
drawnow;
lg.Units = 'points';
pos = lg.Position;
pos(3:4) = pos(3:4) + [6 4.5];
anchor = [.924 .139; .95 .052];
pos(1:2) = frame(1:2) + anchor(j,:).*frame(3:4) - [pos(3) 0];
lg.Position = pos;
lg.Units = 'normalized';
hold(ax,'off');
end

function writeFigure(f,base)
drawnow;
savefig(f,[base '.fig']);
print(f,[base '.eps'],'-depsc2','-painters','-loose');
print(f,[base '.pdf'],'-dpdf','-painters');
print(f,[base '.png'],'-dpng','-r300');
end
