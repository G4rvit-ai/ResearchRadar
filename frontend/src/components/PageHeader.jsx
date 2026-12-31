export default function PageHeader({ icon: Icon, eyebrow, title, description, actions }) {
  return (
    <section className="page-head">
      <div className="page-head-main">
        {Icon && (
          <div className="page-head-icon" aria-hidden="true">
            <Icon size={22} strokeWidth={1.9} />
          </div>
        )}
        <div>
          <div className="eyebrow">{eyebrow}</div>
          <h1 className="page-title">{title}</h1>
          {description && <p className="page-copy">{description}</p>}
        </div>
      </div>
      {actions && <div className="page-head-actions">{actions}</div>}
    </section>
  );
}

export function SectionHeader({ eyebrow, title, description, action }) {
  return (
    <div className="section-head">
      <div>
        {eyebrow && <div className="section-eyebrow">{eyebrow}</div>}
        <h2 className="section-title">{title}</h2>
        {description && <p className="section-copy">{description}</p>}
      </div>
      {action && <div className="section-action">{action}</div>}
    </div>
  );
}
