import { EuiListGroup, EuiListGroupItem } from '@elastic/eui';
import { matchPath, useHref, useLinkClickHandler, useLocation } from "react-router-dom";

const ITEMS = [
    { key: 'home', label: 'Home', path: '/', icon: 'home' },
    { key: 'repository', label: 'List Data Files', path: '/repository/', icon: 'folderClosed' },
    { key: 'training-plans', label: 'TrainingPlans/Models', path: '/training-plans/', icon: 'document' },
    { key: 'datasets', label: 'Manage Datasets', path: '/datasets/', icon: 'database' },
    { key: 'add-dataset', label: 'Add New Dataset', path: '/datasets/add-dataset/', icon: 'plusInCircle' },
    { key: 'node-management', label: 'Node Management', path: '/node-management/', icon: 'node' },
]

const SideNavItem = ({ item, active, onNavigate }) => {
    const href = useHref(item.path)
    const navigate = useLinkClickHandler(item.path)

    return (
        <EuiListGroupItem
            label={item.label}
            iconType={item.icon}
            href={href}
            isActive={active}
            color={active ? 'primary' : 'text'}
            aria-current={active ? 'page' : undefined}
            onClick={(event) => {
                navigate(event)
                if (event.defaultPrevented) {
                    onNavigate()
                }
            }}
        />
    )
}

const SideNav = ({ onNavigate = () => { } }) => {
    const { pathname } = useLocation()

    const selectedKey = ITEMS.filter(
        item => matchPath({ path: item.path, end: item.path === '/' }, pathname)
    ).pop()?.key

    return (
        <EuiListGroup className="side-nav" maxWidth="none" gutterSize="none" size="m">
            {ITEMS.map((item) => (
                <SideNavItem
                    key={item.key}
                    item={item}
                    active={selectedKey === item.key}
                    onNavigate={onNavigate}
                />
            ))}
        </EuiListGroup>
    );
}

export default SideNav;
