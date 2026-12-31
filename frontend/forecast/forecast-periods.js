// In the final feature table, current_human_count belongs to the origin month;
// human_count_lag_12 belongs to the target month minus twelve months.
export const ForecastPeriods = (() => {
  const formatter = new Intl.DateTimeFormat("en-GB", {
    month: "long",
    year: "numeric",
    timeZone: "UTC",
  });

  return {
    from(originMonth, horizon) {
      if (!/^\d{4}-\d{2}$/.test(originMonth)) return null;
      const [year, month] = originMonth.split("-").map(Number);
      const ahead = Number(horizon);
      if (year < 1 || month < 1 || month > 12 || ![1, 2, 3].includes(ahead)) return null;
      const origin = new Date(0);
      origin.setUTCFullYear(year, month - 1, 1);
      const target = new Date(origin);
      target.setUTCMonth(target.getUTCMonth() + ahead);
      const history = new Date(target);
      history.setUTCFullYear(history.getUTCFullYear() - 1);
      const key = (date) =>
        `${String(date.getUTCFullYear()).padStart(4, "0")}-${String(date.getUTCMonth() + 1).padStart(2, "0")}`;
      return {
        targetMonth: key(target),
        historyMonth: key(history),
        origin: formatter.format(origin),
        target: formatter.format(target),
        history: formatter.format(history),
      };
    },
  };
})();
