# Dữ liệu cần có (cột chuẩn hóa)

## A. fs_annual.csv – báo cáo tài chính năm, hợp nhất, phi tài chính (key: symbol, year)
revenue_gross, revenue_net, cogs, gross_profit, fin_expense, interest_expense, selling_exp, admin_exp, op_profit, other_profit, ebt, tax_current, tax_deferred, net_income, net_income_minority, **net_income_parent**, **total_assets**, current_assets, cash, receivables_st, inventory, total_liabilities, current_liabilities, borrowings_st, borrowings_lt, equity, paid_in_capital, cfo, audit_status (nếu có)

## B. prices.csv (key: symbol, date_ref)
Giá đóng cửa điều chỉnh tại ngày giao dịch cuối ≤ 31/03 các năm 2016–2026; số cổ phiếu lưu hành hoặc vốn hóa.

## C. company.csv (key: symbol)
exchange, industry (ICB 1 hoặc 2), listing_date, is_financial, fiscal_year_end

## D. audit.csv (key: symbol, year)
audited (0/1), opinion
